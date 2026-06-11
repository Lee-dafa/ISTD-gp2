# 主网络消融配置

建议按以下顺序训练：

```text
A0: DINOv2 + TinyTargetDecoder
A1: A0 + IPG direct multiply
A2: A0 + IPGFA
A3: A2 + LocalDetailBranch
A4: A3 + EdgeAux
```

额外 prior 贡献验证：

```text
A3-no-prior: DINOv2 + LocalDetailBranch, without IPGFA
A4-no-prior: DINOv2 + LocalDetailBranch + EdgeAux, without IPGFA
```

训练命令：

```bash
python train.py --config configs/ablations/a0_dinov2_decoder.yaml
python train.py --config configs/ablations/a1_prior_direct.yaml
python train.py --config configs/ablations/a2_ipgfa.yaml
python train.py --config configs/ablations/a3_ipgfa_local.yaml
python train.py --config configs/ablations/a4_full.yaml
python train.py --config configs/ablations/a3_no_prior_local.yaml
python train.py --config configs/ablations/a4_no_prior_local_edge.yaml
```

每个配置会保存到独立目录：

```text
outputs/ablations/a0_dinov2_decoder
outputs/ablations/a1_prior_direct
outputs/ablations/a2_ipgfa
outputs/ablations/a3_ipgfa_local
outputs/ablations/a4_full
outputs/ablations/a3_no_prior_local
outputs/ablations/a4_no_prior_local_edge
```
