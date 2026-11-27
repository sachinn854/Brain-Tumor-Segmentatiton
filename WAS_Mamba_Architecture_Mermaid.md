# WAS-Mamba Architecture — Step-by-Step with Mermaid Diagrams

> **Paper:** Zhang et al., *WAS-Mamba: 3D Medical Image Segmentation via Windowed Attention State Space Model*, IEEE TIP Vol. 35, 2026.
> **Code:** `src/models/wasmamba.py` | **Config:** `src/configs/wasmamba_config.py`
> This guide explains **exactly what the paper does, in the order data flows** — with diagrams.

---

## 0. Why WAS-Mamba Exists

| Problem | Solution in WAS-Mamba |
| :--- | :--- |
| Transformer Attention is `O(N²)` — impossible for 3D `128³ = 2M` tokens | **Mamba (Selective Scan)** is `O(N)` — linear SSM |
| Global Mamba loses local detail + is heavy at high resolution | **Windowing** — split volume into `W/8` windows, scan locally |
| Windowing loses global context | **FFT Branch** — global frequency features via `fftn → conv → ifftn` |
| 3D medical needs U-Net skip details | **U-shaped encoder-decoder** with `PatchMerging` / `PatchExpand` + skips |

**One sentence:** *U-Net backbone + Windowed Mamba for efficient 3D scanning + FFT for global frequency.*

---

## 1. Overall U-Shape — The Big Picture

```mermaid
flowchart TD
    A["Input<br/>B, 4, 128, 128, 128<br/>FLAIR/T1/T1Gd/T2"] --> B["PatchEmbed<br/>Conv3d k=2 s=2<br/>B, 64, 64, 64, 96"]
    B --> C["WASLayer 1<br/>dim=96, depth=1"]
    C --> D["PatchMerging<br/>↓2  B, 32, 32, 32, 192"]
    D --> E["WASLayer 2<br/>dim=192, depth=1"]
    E --> F["PatchMerging<br/>↓2  B, 16, 16, 16, 384"]
    F --> G["WASLayer 3<br/>dim=384, depth=1"]
    G --> H["PatchMerging<br/>↓2  B, 8, 8, 8, 768"]
    H --> I["WASLayer 4<br/>dim=768, depth=1<br/>BOTTLENECK"]
    I --> J["WASLayer_up 1<br/>dim=768"]
    J --> K["PatchExpand ↑2<br/>B, 16, 16, 16, 384<br/>+ skip from Layer 3"]
    K --> L["WASLayer_up 2<br/>dim=384"]
    L --> M["PatchExpand ↑2<br/>B, 32, 32, 32, 192<br/>+ skip from Layer 2"]
    M --> N["WASLayer_up 3<br/>dim=192"]
    N --> O["PatchExpand ↑2<br/>B, 64, 64, 64, 96<br/>+ skip from Layer 1"]
    O --> P["WASLayer_up 4<br/>dim=96"]
    P --> Q["Final_PatchExpand ↑2<br/>B, 128, 128, 128, 48"]
    Q --> R["Final Conv Head<br/>Conv3d→BN→SiLU ×2<br/>+ Conv3d → 4 classes"]
    R --> S["Logits<br/>B, 4, 128, 128, 128"]

    style I fill:#f96,stroke:#333,stroke-width:2px
    style S fill:#6f6,stroke:#333,stroke-width:2px
```

### Shape Table (Batch=1)

| Stage | Operation | Output Shape (B, D, H, W, C) | Code |
| :--- | :--- | :--- | :--- |
| Input | — | `1, 128, 128, 128, 4` | — |
| PatchEmbed | `Conv3d 2³ s2` | `1, 64, 64, 64, 96` | `wasmamba.py:93` |
| Layer 1 | WASBlock ×1 | `1, 64, 64, 64, 96` | `WASLayer:547` |
| Merge 1 | `8C → 2C` | `1, 32, 32, 32, 192` | `PatchMerging:109` |
| Layer 2 | ×1 | `1, 32, 32, 32, 192` | — |
| Merge 2 | — | `1, 16, 16, 16, 384` | — |
| Layer 3 | ×1 | `1, 16, 16, 16, 384` | — |
| Merge 3 | — | `1, 8, 8, 8, 768` | — |
| Layer 4 | ×1 | `1, 8, 8, 8, 768` | bottleneck |
| Up 1 | — | `1, 8, 8, 8, 768` | `WASLayer_up:593` |
| Expand 1 | `↑2` | `1, 16, 16, 16, 384` | `PatchExpand:150` |
| Up 2 | + skip | `1, 16, 16, 16, 384` | — |
| Expand 2 | — | `1, 32, 32, 32, 192` | — |
| Up 3 | + skip | `1, 32, 32, 32, 192` | — |
| Expand 3 | — | `1, 64, 64, 64, 96` | — |
| Up 4 | — | `1, 64, 64, 64, 96` | — |
| Final Up | `↑2` | `1, 128, 128, 128, 48` | `Final_PatchExpand:180` |
| Head | `Conv3d` | `1, 4, 128, 128, 128` | `VSSM.forward_final:736` |

---

## 2. PatchEmbed — How 3D Volume Becomes Tokens

```mermaid
flowchart LR
    A["Volume<br/>B, 4, 128, 128, 128"] --> B["Conv3d<br/>kernel=2 stride=2<br/>4 → 96 channels"]
    B --> C["Permute<br/>B,C,D,H,W → B,D,H,W,C"]
    C --> D["LayerNorm on C=96"]
    D --> E["Dropout"]
    E --> F["Tokens<br/>B, 64, 64, 64, 96"]

    style B fill:#9cf,stroke:#333
```

*Each `2×2×2` patch becomes one token. `128/2=64` per axis. Like ViT but 3D.*

---

## 3. PatchMerging — Downsampling (Encoder)

```mermaid
flowchart TD
    A["Input<br/>B, D, H, W, C<br/>e.g. 64, 64, 64, 96"] --> B["Take 8 sub-cubes<br/>x0 = 0::2,0::2,0::2<br/>x1 = 1::2,0::2,0::2<br/>... x7 = 1::2,1::2,1::2"]
    B --> C["Concat on channel<br/>B, D/2, H/2, W/2, 8*C"]
    C --> D["LayerNorm on 8*C"]
    D --> E["Linear 8*C → 2*C<br/>e.g. 768 → 192"]
    E --> F["Output<br/>B, D/2, H/2, W/2, 2*C"]

    style E fill:#fc9,stroke:#333
```

*No pooling — learned downsample. Spatial `÷2`, channel `×2`.*

---

## 4. PatchExpand — Upsampling (Decoder)

```mermaid
flowchart TD
    A["Input<br/>B, D, H, W, C<br/>e.g. 8,8,8,768"] --> B["Linear<br/>C*2 → 4*C<br/>768 → 3072"]
    B --> C["Rearrange<br/>B,D,H,W,4*C →<br/>B,D*2,H*2,W*2,C/2<br/>p1=p2=p3=2"]
    C --> D["LayerNorm on C/2"]
    D --> E["Output<br/>B, D*2, H*2, W*2, C/2"]

    style B fill:#9f9,stroke:#333
    style C fill:#9f9,stroke:#333
```

*Inverse of merging. `Linear` expands, `rearrange` (einops) interleaves to double spatial.*

---

## 5. WASBlock — The Repeating Unit

Every `WASLayer` is just `depth` copies of this:

```mermaid
flowchart TD
    IN["Input x<br/>B, D, H, W, C"] --> LN["LayerNorm"]
    LN --> WSSM["WSSM<br/>Windowed State Space Module<br/>★ CORE ★"]
    WSSM --> DP["DropPath<br/>stochastic depth"]
    DP --> ADD["Residual Add<br/>x + DP(WSSM(LN(x)))"]
    ADD --> OUT["Output<br/>same shape B,D,H,W,C"]
    IN -.-> ADD

    style WSSM fill:#f96,stroke:#333,stroke-width:3px
    style LN fill:#ccf,stroke:#333
```

*Code: `wasmamba.py:528` `WASBlock.forward` — `x = input + drop_path(self_attention(ln_1(input)))`.*

---

## 6. WSSM — The Heart (Zoom In)

This is where the paper's novelty lives. **4 paths in parallel:**

```mermaid
flowchart TD
    A["Input x<br/>B,D,H,W,C<br/>e.g. 64,64,64,96"] --> B["in_proj: Linear<br/>C → 2*d_inner<br/>96 → 384<br/>d_inner=192"]
    B --> C["Split<br/>x: B,D,H,W,192<br/>z: B,D,H,W,192<br/>x=content, z=gate"]
    C --> D["x → permute<br/>B,192,D,H,W"]
    C --> Z["z → keep<br/>for gating later"]

    D --> E["BRANCH A: FFT<br/>Global Frequency"]
    D --> F["BRANCH B: Mamba<br/>Windowed Scan"]

    E --> G["out1<br/>B,192,D,H,W"]
    F --> H["y1,y2,y3,y4<br/>each B,192,D,H,W"]

    G --> I["Fusion per direction<br/>concat([out1, y1]) → Conv2d<br/>... ×4 → y1'+y2'+y3'+y4'"]

    H --> I
    I --> J["out2<br/>B,192,D,H,W"]
    J --> K["catconv<br/>Conv3d+BN+SiLU"]
    K --> L["y gated<br/>y * SiLU(z_proj)"]
    Z --> M["resproj: Linear<br/>192→192 + permute"]
    M --> L
    L --> N["out_proj: Linear<br/>192→96"]
    N --> O["Dropout"]
    O --> P["Output<br/>B,D,H,W,96"]

    style E fill:#9cf,stroke:#333,stroke-width:2px
    style F fill:#f96,stroke:#333,stroke-width:2px
    style I fill:#ff6,stroke:#333,stroke-width:2px
    style L fill:#cf9,stroke:#333
```

---

## 7. Branch A — FFT Frequency Enhancement (Global Context)

Windowing loses global view. FFT fixes it in frequency domain:

```mermaid
flowchart LR
    A["x<br/>B,192,D,H,W<br/>spatial"] --> B["FFT3d<br/>fftn dim=2,3,4<br/>→ complex<br/>re + i·im<br/>FP32"]
    B --> C["finconv on REAL<br/>Conv3d dw 3³<br/>re → re'"]
    B --> D["finconv on IMAG<br/>same kernel<br/>im → im'<br/>bias only on real"]
    C --> E["complex(re', im')"]
    D --> E
    E --> F["IFFT3d<br/>ifftn → .real<br/>back to spatial"]
    F --> G["to dtype<br/>FP32 → orig dtype"]
    G --> H["concat([x, freq])<br/>192+192=384 ch"]
    H --> I["fftconv<br/>Conv3d 384→192<br/>+BN+SiLU"]
    I --> J["out1<br/>B,192,D,H,W"]

    style B fill:#aaf,stroke:#333
    style F fill:#aaf,stroke:#333
    style H fill:#faa,stroke:#333
```

**Key details:**
- `with torch.amp.autocast(enabled=False)` — prevents `ComplexHalf` error.
- Same depthwise `3×3×3` kernel for real & imag (`groups=d_inner`), bias subtracted on imag: `W·re+b + i·W·im`.
- `Code: wasmamba.py:475-493`

---

## 8. Branch B — Windowed Selective Scan (Mamba Core)

### 8.1 High-Level

```mermaid
flowchart TD
    A["x<br/>B,192,D,H,W<br/>after SiLU(Conv3d)"] --> B["forward_core<br/>Windowed Mamba"]

    B --> C["4 Views"]
    C --> C1["View 1: Original<br/>xtf"]
    C --> C2["View 2: Shifted<br/>roll by W/16"]
    C --> C3["View 3: Transposed<br/>H↔W + flip"]
    C --> C4["View 4: Trans+Shifted"]

    C1 --> D["Unfold<br/>kernel=1×window<br/>L → windows"]
    C2 --> D
    C3 --> D
    C4 --> D

    D --> E["Stack<br/>4 × B,C,L<br/>+ Linear → dt,B,C"]
    E --> F["selective_scan_fn<br/>CUDA kernel<br/>4 groups parallel"]
    F --> G["Fold<br/>windows → volume"]
    G --> H["Invert transforms<br/>roll back / flip back"]
    H --> I["y1,y2,y3,y4<br/>B,192,D,H,W"]

    style F fill:#f96,stroke:#333,stroke-width:3px
    style C fill:#ff9,stroke:#333
```

### 8.2 Detailed Scan Flow (forward_corev0)

```mermaid
flowchart TD
    A["Input x<br/>B,C,D,H,W<br/>C=d_inner"] --> B["Compute<br/>window=W/8<br/>L=D·H·W<br/>num_windows=L/window"]
    B --> C{"W % 8 == 0 ?"}

    C -->|Yes| D["Create 4 views<br/>via roll & transpose"]
    D --> D1["xtf = x.flatten(2)<br/>→ Unfold(1,window)"]
    D --> D2["xtf_shift = roll(x)<br/>→ Unfold"]
    D --> D3["xt = x.T(3,4).flip<br/>→ Unfold"]
    D --> D4["xt_shift = roll(xt)<br/>→ Unfold"]
    D1 & D2 & D3 & D4 --> E["xs = stack 4<br/>B,4,C,L"]

    C -->|No| F["Fallback<br/>4 transposes<br/>no Unfold"]

    E --> G["Projections<br/>xs → x_proj → dt,B,C<br/>dt: rank=C/32"]
    G --> H["dt_proj<br/>Linear rank→C<br/>+ A_log(exp) + D"]
    H --> I["selective_scan_fn<br/>xs,dts,As,Bs,Cs,Ds<br/>B,4*C,L"]
    I --> J["Unpatch: Fold<br/>4 groups →<br/>Fold(1,L) → view"]
    J --> K["Invert<br/>y2 roll back<br/>y3/y4 transpose+flip back"]
    K --> L["y1,y2,y3,y4"]

    F --> G

    style I fill:#f96,stroke:#333,stroke-width:2px
    style B fill:#9cf,stroke:#333
    style E fill:#ff9,stroke:#333
```

**Example at `64³`:**
- `W=64, window=8, L=262144, num_windows=32768`
- `Unfold(1,8)` chunks `1×262144` into `32768` windows of `8` — each window scanned independently by Mamba.
- Shifted view covers cross-window connections (like Swin shift).
- `Code: wasmamba.py:380-467`

---

## 9. Fusion — Combining Global + Directional

```mermaid
flowchart TD
    A["out1 from FFT<br/>B,192,D,H,W"] --> B1["concat([out1,y1])<br/>384 ch"]
    A --> B2["concat([out1,y2])"]
    A --> B3["concat([out1,y3])"]
    A --> B4["concat([out1,y4])"]

    B1 --> C1["y1conv<br/>Conv2d on<br/>B*D,C,H,W<br/>384→192"]
    B2 --> C2["y2conv<br/>same"]
    B3 --> C3["y3conv"]
    B4 --> C4["y4conv"]

    C1 --> D["Sum<br/>out2 = y1'+y2'+y3'+y4'"]
    C2 --> D
    C3 --> D
    C4 --> D

    D --> E["catconv<br/>Conv3d dw 3³ +BN+SiLU"]
    E --> F["y * SiLU(z)<br/>gated by z branch"]
    F --> G["out_proj<br/>Linear 192→C"]

    style C1 fill:#fca,stroke:#333
    style D fill:#ff6,stroke:#333,stroke-width:2px
    style F fill:#cf9,stroke:#333
```

*Each direction gets its own `Conv2d` on `B*D` slices (treat D as batch). Then sum → depthwise `3³` → gated.*

*Code: `wasmamba.py:500-525`*

---

## 10. Full VSSM Forward (Putting It All Together)

```mermaid
sequenceDiagram
    participant In as Input B,4,128³
    participant PE as PatchEmbed
    participant Enc as Encoder<br/>Layers 1-4
    participant Dec as Decoder<br/>Layers_up 1-4
    participant Head as Final Head
    participant Out as Logits B,4,128³

    In->>PE: Conv3d 2³ → 64³,96
    PE->>Enc: Tokens
    Note over Enc: For each layer:<br/>WASBlock × depth<br/>+ PatchMerging ↓2<br/>Save skip
    Enc->>Dec: Bottleneck 8³,768
    Note over Dec: For each layer_up:<br/>if inx>0: x + skip[-inx]<br/>WASBlock × depth<br/>+ PatchExpand ↑2
    Dec->>Head: 128³,48
    Head->>Head: permute + Conv3d×3
    Head->>Out: B,4,128,128,128
```

---

## 11. Summary — Why This Design Works

| Component | What it does | Why needed |
| :--- | :--- | :--- |
| **PatchEmbed/Merge/Expand** | Hierarchical 2× down/up | Multi-scale features, U-Net skips |
| **LayerNorm + Residual** | Stable deep training | Same as Transformer |
| **FFT Branch** | Global frequency via `fftn→conv→ifftn` | Compensates windowing's local-only view |
| **4-View Windowing** | Original + shifted + transposed + trans+shifted | Covers all scan directions, like Swin |
| **Unfold/Fold** | Chunks `L` into windows of `W/8` | Makes Mamba efficient per window |
| **Selective Scan (Mamba)** | Linear SSM with input-dependent `A,B,C,dt` | `O(N)` long-range modeling, replaces Attention |
| **y1-4 Conv2d + Sum** | Fuse 4 directional scans + FFT | Learnable fusion per direction |
| **Gating `y*SiLU(z)`** | Content-dependent gate | Mamba's selective mechanism (like GLU) |

**In one diagram:**

```mermaid
flowchart TD
    A["3D MRI<br/>128³"] --> B["Hierarchical Tokens"]
    B --> C["WASBlock<br/>LN → WSSM → Residual"]
    C --> D["WSSM =<br/>FFT global +<br/>Mamba 4-dir local +<br/>Conv fusion +<br/>Gate"]
    D --> E["U-Net<br/>Encoder ↓ + Skips + Decoder ↑"]
    E --> F["Dense Logits<br/>per voxel class"]

    style C fill:#f96,stroke:#333,stroke-width:2px
    style D fill:#ff9,stroke:#333,stroke-width:2px
```

---

## 12. File References

| Concept | File | Lines |
| :--- | :--- | :--- |
| VSSM + WASMamba wrapper | `src/models/wasmamba.py` | `639-784` |
| WASBlock | `src/models/wasmamba.py` | `528-544` |
| WSSM (FFT+Mamba) | `src/models/wasmamba.py` | `202-526` |
| forward_core (windows + scan) | `src/models/wasmamba.py` | `380-467` |
| PatchEmbed/Merge/Expand | `src/models/wasmamba.py` | `93-199` |
| Config (depths, dims) | `src/configs/wasmamba_config.py` | `40-58` |
| Loss (Dice+CE) | `src/losses/losses.py` | `129-148` |
| Train loop | `src/engine/train.py` | `373-510` |

---

*Tip: Open this file in VS Code (Markdown Preview) or GitHub — all mermaid diagrams render automatically. Branch: `perf/verified-lowrisk`.*
