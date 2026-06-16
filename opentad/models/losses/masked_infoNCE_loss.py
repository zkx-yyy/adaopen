import torch
import torch.nn as nn
import torch.nn.functional as F

class InfoNCELoss(nn.Module):
    """
    Supervised InfoNCE (同类皆正样本) + 背景L2收缩
    - mask: [B,T], 值域0~K, 0=背景
    - lambda_bg: 控制背景压缩强度
    """

    def __init__(self, dim, temperature=0.07, bidirectional=False, MLP=False, print_interval=50):
        super().__init__()
        self.temperature = temperature
        self.bidirectional = bidirectional
        self.ln_vis = nn.LayerNorm(dim, eps=1e-6)
        self.if_mlp = MLP

        # self.print_interval = print_interval
        # # 注册内部迭代计数器，兼容旧模型
        # try:
        #     self.register_buffer("iter_count", torch.zeros(1, dtype=torch.long))
        # except Exception:
        #     if not hasattr(self, "iter_count"):
        #         self.iter_count = torch.zeros(1, dtype=torch.long)

    def forward(self, caption, label_gt, mask=None, lambda_bg=0.0):
        """
        caption: [B,T,C]
        label_gt: [B,T,C]
        mask: [B,T] (0=背景, >0为类别ID)
        """

        # flatten
        if caption.dim() == 3:
            B, T, C = caption.shape
            caption = caption.reshape(B * T, C)
            label_gt = label_gt.reshape(B * T, C)
            if mask is not None:
                mask = mask.reshape(B * T)

        N = caption.size(0)
        device = caption.device

        # --- 动作掩码 ---
        act_mask = (mask > 0).float() if mask is not None else torch.ones(N, device=device)
        is_act = act_mask.bool()
        is_bg = ~is_act

        # --- 背景L2收缩 ---
        if lambda_bg > 0:
            bg_mask = is_bg.unsqueeze(-1).float()
            loss_bg = ((caption ** 2) * bg_mask).sum() / ((bg_mask.sum() * caption.size(-1)) + 1e-6)
        else:
            loss_bg = torch.tensor(0.0, device=device, requires_grad=True)

        # --- 归一化 ---
        if self.if_mlp:
            caption = F.normalize(self.ln_vis(caption), dim=-1)
        else:
            caption = F.layer_norm(caption, caption.shape[-1:], eps=1e-6)
            caption = F.normalize(caption, dim=-1, eps=1e-6)
        label_gt = F.normalize(F.layer_norm(label_gt, label_gt.shape[-1:], eps=1e-6), dim=-1, eps=1e-6)
        # 我设计的
        vid_ids = torch.arange(B, device=device).repeat_interleave(T) if 'B' in locals() else None

        # 行 row：仅动作帧；列 col：全体帧（含动作+背景）
        row_idx = is_act.nonzero(as_tuple=True)[0]  # [num_act] 动作帧在B*T的索引
        caption_row = caption[row_idx]  # [num_act, C] 动作帧GIT特征,caption_cat
        row_cls = mask[row_idx].long()  # [num_act] 动作帧的类别ids, cls_ids
        row_vid = vid_ids[row_idx]  # [num_act] batch索引，表示某帧属于哪个视频, vid_ids

        label_col = label_gt  # [N, C]  不筛掉背景, all_label(背景+embeding lookup)
        col_cls = mask.long()  # [N] cls_ids, for same class
        col_vid = vid_ids  # [N] vid_ids

        num_act = caption_row.size(0)
        import torch.distributed as dist #！
        rank = dist.get_rank() if dist.is_initialized() else 0 #！
        if num_act == 0:
            print(f"[Rank {rank}] 出现无动作帧实例")
            return lambda_bg * loss_bg

        # 相似度（行对列）
        logits = (caption_row @ label_col.t()) / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()

        # --- 构造同视频/同类/异类/背景掩码（行: num_act, 列: N）---
        same_video = (row_vid.unsqueeze(1) == col_vid.unsqueeze(0))
        same_class = (row_cls.unsqueeze(1) == col_cls.unsqueeze(0))
        pos_mask = same_video & same_class  # 分子掩码：同视频同类
        neg_mask = same_video & ((col_cls == 0) | (~same_class))  # 分母掩码: 同视频(异类 + 背景)

        # “自身帧”作为正样本（若希望保留可去掉这行）
        full_idx = torch.arange(N, device=device)
        self_col = full_idx[row_idx]  # 每个行对应在列中的“自身列索引”
        pos_mask[torch.arange(num_act, device=device), self_col] = True  # 保留当前帧与当前帧的label这一“正”对, 即分子 = self_pair + same_class_pairs
        # --- 7:3 采样策略 ---
        ratio_pos, ratio_neg = 0.7, 0.3
        max_pos_per_row = 64
        max_neg_per_row = 256
        min_pos_per_row = 1
        min_neg_per_row = 1

        keep_mask = torch.zeros_like(logits, dtype=torch.bool)  # [num_act, N]
        pos_keep_mask = torch.zeros_like(keep_mask)
        neg_keep_mask = torch.zeros_like(keep_mask)

        for i in range(num_act):
            # 候选
            pos_idx = pos_mask[i].nonzero(as_tuple=True)[0]
            neg_idx = neg_mask[i].nonzero(as_tuple=True)[0]

            # 至少保1个正样本；若没有同视频同类（极端），用自身列兜底
            if pos_idx.numel() == 0:
                pos_idx = self_col[i].unsqueeze(0)

            # 限制正样本数量（可随机或取最相似top-k；这里取top-k更稳）
            k_pos = min(max_pos_per_row, max(min_pos_per_row, pos_idx.numel()))
            if pos_idx.numel() > k_pos:
                topk_pos = torch.topk(logits[i, pos_idx], k=k_pos, largest=True).indices  # logits[i, pos_idx]取i和所有正样本j的ij相似度, 再取top-k
                pos_idx = pos_idx[topk_pos]
            pos_keep_mask[i, pos_idx] = True  # 改写初始化的keep_mask,保留分子中的采样
            pos_kept = pos_idx.numel()

            # 目标负样本数量，按 7:3 比例近似：neg ≈ pos * (0.3/0.7)
            target_neg = int(torch.ceil(torch.tensor(pos_kept * ratio_neg / ratio_pos)).item())
            target_neg = max(min_neg_per_row, min(max_neg_per_row, target_neg, neg_idx.numel()))

            if target_neg > 0 and neg_idx.numel() > 0:
                # 选“难负样本”：按相似度 top-k
                topk_neg = torch.topk(logits[i, neg_idx], k=target_neg, largest=True).indices
                sel_neg = neg_idx[topk_neg]
                neg_keep_mask[i, sel_neg] = True # 改写初始化的keep_mask,保留分母中的采样

        # 合并：仅保留分子（正）+ 分母（正+负）中的采样
        keep_mask = pos_keep_mask | neg_keep_mask

        # 保底：若某行全 False，至少保留一个正样本（自身列）
        row_all_false = (~keep_mask).all(dim=1)
        if row_all_false.any():
            keep_mask[row_all_false, self_col[row_all_false]] = True
            pos_keep_mask[row_all_false, self_col[row_all_false]] = True   # 前面已保留了i=j的对

        # 屏蔽未保留的列
        logits = logits.masked_fill(~keep_mask, -10.0)

        # # --- 调试统计 ---
        # with torch.no_grad():
        #     avg_pos_kept = pos_keep_mask.sum(dim=1).float().mean()
        #     avg_neg_kept = neg_keep_mask.sum(dim=1).float().mean()
        #     print(f"[Debug kept] pos={avg_pos_kept:.1f}, neg={avg_neg_kept:.1f}")
        #
        #     pos_vals = logits.masked_select(pos_keep_mask)
        #     neg_vals = logits.masked_select(neg_keep_mask)
        #     if pos_vals.numel() > 0 and neg_vals.numel() > 0:
        #         print(f"[Debug sim] pos_mean={pos_vals.mean():+.3f} neg_mean={neg_vals.mean():+.3f} "
        #               f"gap={(pos_vals.mean() - neg_vals.mean()):+.3f}")

        # --- 计算 SupCon(out)：分子仅累加“保留的正样本” ---
        log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        pos_count = pos_keep_mask.sum(dim=1).clamp_min(1)
        loss_i = -(log_prob * pos_keep_mask.float()).sum(dim=1) / pos_count
        loss_infonce = loss_i.mean()

        return loss_infonce + lambda_bg * loss_bg   # lambda_bg=0.2
