import torch
import torch.nn as nn

from ..builder import DETECTORS
from .single_stage import SingleStageDetector
from ..bricks import Scale, AffineDropPath
from ..necks.tirm import TIR_Block


@DETECTORS.register_module()
class ActionFormer(SingleStageDetector):
    def __init__(
        self,
        projection,
        rpn_head,
        neck=None,
        backbone=None,
        # git_backbone=None,
    ):
        super().__init__(
            backbone=backbone,
            neck=neck,
            projection=projection,
            rpn_head=rpn_head,
        )

        # channels = projection.out_channels    # 颈部改进,非当前重点,先搞定多模态/融合,再做颈部凑数创新
        # self.tirm = TIR_Block(channels)

        n_mha_win_size = self.projection.n_mha_win_size
        if isinstance(n_mha_win_size, int):
            self.mha_win_size = [n_mha_win_size] * (1 + projection.arch[-1])
        else:
            assert len(n_mha_win_size) == (1 + projection.arch[-1])
            self.mha_win_size = n_mha_win_size
        self.max_seq_len = self.projection.max_seq_len

        max_div_factor = 1
        for s, w in zip(rpn_head.prior_generator.strides, self.mha_win_size):
            stride = s * (w // 2) * 2 if w > 1 else s
            assert (
                self.max_seq_len % stride == 0
            ), f"max_seq_len {self.max_seq_len} must be divisible by fpn stride and window size {stride}"
            if max_div_factor < stride:
                max_div_factor = stride
        self.max_div_factor = max_div_factor

    def pad_data(self, inputs, masks):
        feat_len = inputs.shape[-1]
        if feat_len == self.max_seq_len:
            return inputs, masks
        elif feat_len < self.max_seq_len:
            max_len = self.max_seq_len
        else:  # feat_len > self.max_seq_len
            max_len = feat_len
            # pad the input to the next divisible size
            stride = self.max_div_factor
            max_len = (max_len + (stride - 1)) // stride * stride

        padding_size = [0, max_len - feat_len]
        inputs = torch.nn.functional.pad(inputs, padding_size, value=0)
        pad_masks = torch.zeros((inputs.shape[0], max_len), device=masks.device).bool()
        pad_masks[:, :feat_len] = masks
        return inputs, pad_masks

    def forward_train(self, inputs, masks, metas, gt_segments, gt_labels, gt_labels_text, **kwargs): # for txt : gt_labels_text
        losses = dict()
        if self.with_backbone:
            # out = self.backbone(inputs,  gt_segments, gt_labels, gt_labels_text, metas, **kwargs)       # 调取的是backbone_wrapper，封装调取的是vit_adapter, return BCT  # for txt, kwargs生成类别矩阵
            # x = out["features"]    # GIT版本用此上两行
            x = self.backbone(inputs, gt_segments, gt_labels, gt_labels_text, metas, **kwargs)
        else:
            x = inputs

        if isinstance(x, dict):
            if "infonce_loss" in x:
                losses["infonce_loss"] = x["infonce_loss"]
            x = x["features"]

        # pad the features and unsqueeze the mask for actionformer
        x, masks = self.pad_data(x, masks)           # 检查序列长度是否符合要求，否则进行填充

        if self.with_projection:
            x, masks = self.projection(x, masks)   # BCT

        if self.with_neck:
            x, masks = self.neck(x, masks) # 原始颈部
            # x = self.tirm(x)     # 颈部改进,非当前重点,先搞定多模态/融合,再做颈部凑数创新

        loc_losses = self.rpn_head.forward_train(
            x,
            masks,
            gt_segments=gt_segments,
            gt_labels=gt_labels,
            gt_labels_text=gt_labels_text, # for txt
            **kwargs,
        )
        losses.update(loc_losses)

        # only key has loss will be record
        losses["cost"] = sum(_value for _key, _value in losses.items())  # 关系检测loss是否影响SSA, _value for _key, _value in losses.items() if "infonce" not in _key
        return losses

    def forward_test(self, inputs, masks, metas=None, infer_cfg=None, gt_segments=None, gt_labels=None, gt_labels_text=None, **kwargs): # for txt : gt_segments, gt_labels, gt_labels_text,
        if self.with_backbone:
            x = self.backbone(inputs, gt_segments, gt_labels, gt_labels_text, metas, **kwargs)  # for txt : gt_segments, gt_labels_text, kwargs生成类别矩阵, metas for qwen
        else:
            x = inputs

        x, masks = self.pad_data(x, masks)

        if self.with_projection:
            x, masks = self.projection(x, masks)

        if self.with_neck:
            x, masks = self.neck(x, masks)

        rpn_proposals, rpn_scores = self.rpn_head.forward_test(x, masks, **kwargs)
        predictions = rpn_proposals, rpn_scores
        return predictions

    def get_optim_groups(self, cfg):
        # separate out all parameters that with / without weight decay
        # see https://github.com/karpathy/minGPT/blob/master/mingpt/model.py#L134
        decay = set()
        no_decay = set()
        whitelist_weight_modules = (nn.Linear, nn.Conv1d)
        blacklist_weight_modules = (nn.LayerNorm, nn.GroupNorm,  nn.BatchNorm1d) # !

        # loop over all modules / params
        for mn, m in self.named_modules():
            for pn, p in m.named_parameters():
                fpn = "%s.%s" % (mn, pn) if mn else pn  # full param name

                # exclude the backbone parameters
                if fpn.startswith("backbone"):
                    continue

                if pn.endswith("bias"):
                    # all biases will not be decayed
                    no_decay.add(fpn)
                elif pn.endswith("weight") and isinstance(m, whitelist_weight_modules):
                    # weights of whitelist modules will be weight decayed
                    decay.add(fpn)
                elif pn.endswith("weight") and isinstance(m, blacklist_weight_modules):
                    # weights of blacklist modules will NOT be weight decayed
                    no_decay.add(fpn)
                elif pn.endswith("scale") and isinstance(m, (Scale, AffineDropPath)):
                    # corner case of our scale layer
                    no_decay.add(fpn)
                elif pn.endswith("rel_pe"):
                    # corner case for relative position encoding
                    no_decay.add(fpn)

        # validate that we considered every parameter
        param_dict = {pn: p for pn, p in self.named_parameters() if not pn.startswith("backbone")}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert len(inter_params) == 0, "parameters %s made it into both decay/no_decay sets!" % (str(inter_params),)
        assert (
            len(param_dict.keys() - union_params) == 0
        ), "parameters %s were not separated into either decay/no_decay set!" % (str(param_dict.keys() - union_params),)

        # create the pytorch optimizer object
        optim_groups = [
            {
                "params": [param_dict[pn] for pn in sorted(list(decay))],
                "weight_decay": cfg["weight_decay"],
                "lr": cfg["lr"],
            },
            {"params": [param_dict[pn] for pn in sorted(list(no_decay))], "weight_decay": 0.0, "lr": cfg["lr"]},
        ]
        return optim_groups


"""
打印lora梯度,监控训练信息，现已弃用微lora调方案
"""
# def monitor_lora_gradients(model, keyword="lora"):
#     """
#     检查 LoRA 参数的梯度流动情况。
#     Args:
#         model: 含 LoRA 模块的模型（如 self.git_backbone）
#         keyword: 匹配 LoRA 参数名的关键词（通常为 "lora"）
#     """
#     grad_norms = []
#     nonzero_count = 0
#     total_count = 0
#
#     for name, param in model.named_parameters():
#         if keyword in name and param.requires_grad:
#             total_count += 1
#             if param.grad is not None:
#                 norm = param.grad.data.norm().item()
#                 grad_norms.append(norm)
#                 if norm > 1e-9:
#                     nonzero_count += 1
#
#     if len(grad_norms) == 0:
#         print("[LoRA Grad Monitor] ❌ No LoRA params found or requires_grad=False")
#     else:
#         mean_norm = sum(grad_norms) / len(grad_norms)
#         ratio = nonzero_count / total_count * 100
#         print(f"[LoRA Grad Monitor] mean_grad_norm={mean_norm:.6e}, nonzero_ratio={ratio:.1f}% ({nonzero_count}/{total_count})")
