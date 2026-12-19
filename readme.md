# Image Completion

### File Description

Three sets of images are provided in the `completion` folder:

- `input<i>.jpg`: The original image to be completed.
- `input<i>_mask.jpg`: The black regions indicate the areas to be removed and filled in.
- `input<i>_patch.jpg`: The candidate patch image used to fill the missing regions.

The images in each set are displayed below, from left to right: Input, Mask, and Patch.

### Case 1

<div style="display: flex; gap: 12px; align-items: center;">
  <div style="flex: 1; text-align: center;">
    <p>Input</p>
    <img src="completion/input1.jpg" style="width: 100%; height: 220px; object-fit: contain;">
  </div>
  <div style="flex: 1; text-align: center;">
    <p>Mask</p>
    <img src="completion/input1_mask.jpg" style="width: 100%; height: 220px; object-fit: contain;">
  </div>
  <div style="flex: 1; text-align: center;">
    <p>Patch</p>
    <img src="completion/input1_patch.jpg" style="width: 100%; height: 220px; object-fit: contain;">
  </div>
</div>

### Case 2

<div style="display: flex; gap: 12px; align-items: center;">
  <div style="flex: 1; text-align: center;">
    <p>Input</p>
    <img src="completion/input2.jpg" style="width: 100%; height: 220px; object-fit: contain;">
  </div>
  <div style="flex: 1; text-align: center;">
    <p>Mask</p>
    <img src="completion/input2_mask.jpg" style="width: 100%; height: 220px; object-fit: contain;">
  </div>
  <div style="flex: 1; text-align: center;">
    <p>Patch</p>
    <img src="completion/input2_patch.jpg" style="width: 100%; height: 220px; object-fit: contain;">
  </div>
</div>

### Case 3

<div style="display: flex; gap: 12px; align-items: center;">
  <div style="flex: 1; text-align: center;">
    <p>Input</p>
    <img src="completion/input3.jpg" style="width: 100%; height: 220px; object-fit: contain;">
  </div>
  <div style="flex: 1; text-align: center;">
    <p>Mask</p>
    <img src="completion/input3_mask.jpg" style="width: 100%; height: 220px; object-fit: contain;">
  </div>
  <div style="flex: 1; text-align: center;">
    <p>Patch</p>
    <img src="completion/input3_patch.jpg" style="width: 100%; height: 220px; object-fit: contain;">
  </div>
</div>


### Core Algorithms

#### 1. Context Matching

The missing region is first dilated to obtain an expanded region. The context region is then defined as the expanded region minus the original missing region, forming a band of known pixels surrounding the missing region.

This context region is used to match the candidate patch image, with the goal of ensuring visual consistency between the patch and the surrounding image.

The matching process uses pixel-wise SSD (Sum of Squared Differences) in the L*a*b* color space.

#### 2. Graph Cut

A graph is constructed over the dilated mask region \(B\), where each pixel corresponds to a node. The goal is to determine whether each pixel should come from the original image or the candidate patch by minimizing an energy function.

Define the binary labels as:

$$
L_p=
\begin{cases}
0 & \text{Use the original image pixel}\\
1 & \text{Use the patch pixel}
\end{cases}
$$

The optimization objective is:

$$
\boxed{
\min_L E(L)
=
\sum_{p\in B}D_p(L_p)
+
\sum_{(p,q)\in\mathcal N}V_{pq}(L_p,L_q)
}
$$

The energy function consists of two components:

**(1) Unary Cost: Pixel Selection Cost**

$$
D_p(L_p)=
\begin{cases}
\lambda_d\frac{d(p,M)}{k}, & L_p=1\\
0, & L_p=0
\end{cases}
$$

Here, \(d(p,M)\) denotes the distance from pixel \(p\) to the missing region, and \(k\) is the context radius. This term penalizes the use of patch pixels farther away from the missing region, encouraging the preservation of the original image context.

**(2) Pairwise Cost: Seam Cost**

$$
V_{pq}(L_p,L_q)
=
\lambda_s(g_p+g_q)
\cdot \mathbb{I}(L_p\neq L_q)
$$

where:

$$
g_p=
\left\|\nabla(I_{\mathrm{Lab}}-P_{\mathrm{Lab}})_p\right\|_2
$$

represents the gradient difference between the original image and the patch in the L\*a\*b\* color space.

This term penalizes seams between adjacent pixels assigned different labels. It encourages the seam to pass through regions where the gradient difference between the original image and the patch is small, thereby reducing discontinuities along the blending boundary.

**(3) Hard Constraints**

- Pixels in the missing region must come from the patch: \(L_p=1\).
- Pixels on the outer boundary of the dilated region \(B\) must retain their original values: \(L_p=0\).

These constraints are enforced by assigning a sufficiently large penalty value, \(INF\), to invalid label assignments.

Finally, Graph Cut is used to solve the binary energy minimization problem and obtain the optimal pixel labeling, enabling adaptive and seamless blending between the patch and the original image.

#### 3. Poisson Blending

The final stage applies the classical Poisson blending algorithm. Two implementations are evaluated: OpenCV's `seamlessClone` function and our own implementation based on the discrete formulation of Poisson blending.

### Experimental Results

Three image completion cases are selected to compare OpenCV's `seamlessClone` with our own discrete Poisson blending implementation.

**Case 1**

- OpenCV seamlessClone

  ![Case 1 - OpenCV](results/Figure_1.png)

- Our implementation

  ![Case 1 - Ours](results/Figure_1_spl.png)

**Case 2**

- OpenCV seamlessClone

  ![Case 2 - OpenCV](results/Figure_2.png)

- Our implementation

  ![Case 2 - Ours](results/Figure_2_spl.png)

**Case 3**

- OpenCV seamlessClone

  ![Case 3 - OpenCV](results/Figure_3.png)

- Our implementation

  ![Case 3 - Ours](results/Figure_3_spl.png)

### Experimental Analysis


Initially, I used OpenCV's seamlessClone for Poisson blending, expecting it to be a convenient solution. However, some completed regions appeared unexpectedly dark or bright. I initially suspected issues with the preceding graph-cut stage, so I reran and visualized each step individually, confirming that the earlier stages were working correctly.

After inspecting the seamlessClone implementation, I found that it applies erosion to the boundary region before blending. While this can be beneficial in general, it was unnecessary in our pipeline: graph cut had already identified an optimal seam, and further erosion interfered with that result. I therefore implemented Poisson blending directly using its discrete formulation, which produced substantially better results.

### Running Instructions

Run the following command from the project root directory:

```bash
python completion_match.py --index 1 --k 40
```

- `--index`: Specifies which input image set to process (1–3).
- `--k`: Specifies the dilation kernel size used in the context matching stage.

The following `k` values are recommended for the three tested image sets:

| Image Set | Recommended `k` |
|---|---:|
| 1 | 40 |
| 2 | 80 |
| 3 | 80 |

These values were selected empirically and may need adjustment for other images.