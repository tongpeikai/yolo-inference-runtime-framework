# Architecture

```text
model output tensor [B,N,5+C]
          |
          v
  contract validation ------> reject NaN/Inf/negative/oversized boxes
          |
          v
  decode xywh -> xyxy + score/class
          |
          +--> CPU reference + class-aware NMS --> detections
          |
          +--> CUDA decode buffer -> selectable NMS backend --> detections
          |
          v
  benchmark measurements -> JSON / CSV / Markdown
```

The CPU path is deliberately simple and deterministic. The CUDA path mirrors the decode contract and leaves NMS policy explicit, making CPU-vs-GPU differential testing possible without coupling the core to DeepStream or TensorRT.
