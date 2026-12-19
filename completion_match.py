
import os
import re
import cv2
import numpy as np
import maxflow
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
import argparse


def preprocess(image_path, mask_path, patch_path):
    """
    Read input image, mask and candidate patch.

    Convention:
        Black pixels in mask indicate missing regions.
    """

    image = cv2.imread(image_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    patch = cv2.imread(patch_path)

    if image is None or mask is None or patch is None:
        raise FileNotFoundError("Failed to load one or more images.")

    if image.shape[:2] != mask.shape[:2]:
        raise ValueError("Input image and mask must have the same dimensions.")

    # True means missing; black pixels in the mask are missing.
    missing = mask < 128

    return image, missing, patch


def extract_context(missing, k):
    """
    Extract the region within k pixels of the missing region.

    B: dilated missing region, including the hole itself.
    context: B excluding the missing region.

    Only context is used for image matching.
    """

    if k < 1:
        raise ValueError("k must be >= 1.")

    # Dilate the missing region by k pixels.
    kernel = np.ones((2 * k + 1, 2 * k + 1), dtype=np.uint8)

    dilated = cv2.dilate(
        missing.astype(np.uint8),
        kernel,
        iterations=1
    ).astype(bool)

    # Valid pixels surrounding the hole.
    context = dilated & (~missing)

    # Bounding box of the dilated region B.
    ys, xs = np.where(dilated)

    if len(ys) == 0:
        raise ValueError("Missing region is empty.")

    y_min, y_max = ys.min(), ys.max() + 1
    x_min, x_max = xs.min(), xs.max() + 1

    bbox = (y_min, y_max, x_min, x_max)

    return dilated, context, bbox


def find_best_translation(image, patch, context, bbox):
    """
    Search all valid translations of the context region inside patch.

    Matching metric:
        Sum of squared L*a*b* differences over valid context pixels.

    Returns:
        best_dy, best_dx: top-left position of the matched region in patch.
        best_error: mean squared error per valid pixel and color channel.
    """

    y_min, y_max, x_min, x_max = bbox

    # Crop the bounding box of B from the input image.
    image_crop = image[y_min:y_max, x_min:x_max]
    context_crop = context[y_min:y_max, x_min:x_max]

    h, w = image_crop.shape[:2]

    # The patch must be large enough to contain the entire bounding box.
    if patch.shape[0] < h or patch.shape[1] < w:
        raise ValueError(
            "Patch is smaller than the bounding box of the context region."
        )

    if not np.any(context_crop):
        raise ValueError("Context region contains no valid pixels.")

    # Convert both images to Lab color space.
    image_lab = cv2.cvtColor(image_crop, cv2.COLOR_BGR2LAB)
    patch_lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)

    image_lab = image_lab.astype(np.float32)
    patch_lab = patch_lab.astype(np.float32)

    # OpenCV template matching uses non-zero mask pixels.
    match_mask = context_crop.astype(np.uint8) * 255

    # Search the input context template throughout the candidate patch.
    # TM_SQDIFF computes the sum of squared differences.
    result = cv2.matchTemplate(
        patch_lab,
        image_lab,
        cv2.TM_SQDIFF,
        mask=match_mask
    )

    # Find the translation with the smallest SSD.
    min_val, _, min_loc, _ = cv2.minMaxLoc(result)

    best_dx, best_dy = min_loc

    # Normalize by the number of compared color values.
    num_values = np.count_nonzero(context_crop) * 3
    best_error = min_val / num_values

    return best_dy, best_dx, best_error

def graph_cut(
    image,
    patch,
    missing,
    dilated,
    patch_origin,
    k,
    lambda_distance=10.0,
    lambda_seam=1.0
):
    """
    Perform graph-cut seam finding.

    Labels:
        0: Keep the original image pixel.
        1: Use the corresponding patch pixel.

    Constraints:
        - Missing pixels must come from patch.
        - The outer boundary of B must remain from the original image.
        - Using patch pixels farther from the missing region is more expensive.

    Args:
        image: Original BGR image.
        patch: Candidate BGR patch.
        missing: Boolean mask; True indicates missing pixels.
        dilated: Boolean mask of B (dilated missing region).
        patch_origin: (y, x), patch's top-left position in image coordinates.
        k: Context radius used during dilation.
        lambda_distance: Weight of the distance penalty.
        lambda_seam: Weight of the seam cost.

    Returns:
        result: Composite image after graph cut.
        patch_mask: Boolean mask indicating pixels selected from patch.
        seam_mask: Boolean mask indicating the seam boundary.
    """

    origin_y, origin_x = patch_origin
    image_h, image_w = image.shape[:2]

    # --------------------------------------------------
    # 1. Extract the bounding box of B
    # --------------------------------------------------

    ys, xs = np.where(dilated)

    if len(ys) == 0:
        raise ValueError("Dilated mask is empty.")

    y_min, y_max = ys.min(), ys.max() + 1
    x_min, x_max = xs.min(), xs.max() + 1

    image_crop = image[y_min:y_max, x_min:x_max]
    dilated_crop = dilated[y_min:y_max, x_min:x_max]
    missing_crop = missing[y_min:y_max, x_min:x_max]

    h, w = image_crop.shape[:2]

    # --------------------------------------------------
    # 2. Extract the corresponding patch region
    # --------------------------------------------------

    patch_y_min = y_min - origin_y
    patch_y_max = y_max - origin_y
    patch_x_min = x_min - origin_x
    patch_x_max = x_max - origin_x

    if (
        patch_y_min < 0
        or patch_x_min < 0
        or patch_y_max > patch.shape[0]
        or patch_x_max > patch.shape[1]
    ):
        raise ValueError("B is not fully contained in the aligned patch.")

    patch_crop = patch[
        patch_y_min:patch_y_max,
        patch_x_min:patch_x_max
    ]

    # --------------------------------------------------
    # 3. Compute gradient difference
    # --------------------------------------------------

    image_lab = cv2.cvtColor(image_crop, cv2.COLOR_BGR2LAB)
    patch_lab = cv2.cvtColor(patch_crop, cv2.COLOR_BGR2LAB)

    image_lab = image_lab.astype(np.float32)
    patch_lab = patch_lab.astype(np.float32)

    # Difference between corresponding pixels.
    difference = image_lab - patch_lab

    # Compute spatial gradients of the image difference.
    grad_x = cv2.Sobel(
        difference,
        cv2.CV_32F,
        1, 0,
        ksize=3
    )

    grad_y = cv2.Sobel(
        difference,
        cv2.CV_32F,
        0, 1,
        ksize=3
    )

    gradient_difference = np.sqrt(
        np.sum(grad_x ** 2 + grad_y ** 2, axis=2)
    )

    # --------------------------------------------------
    # 4. Compute distance to missing region
    # --------------------------------------------------

    # Distance transform: each valid pixel gets its
    # distance to the nearest missing pixel.
    distance = cv2.distanceTransform(
        (~missing_crop).astype(np.uint8),
        cv2.DIST_L2,
        3
    )

    # --------------------------------------------------
    # 5. Build the graph
    # --------------------------------------------------

    # Only pixels inside B become graph nodes.
    node_map = np.full((h, w), -1, dtype=np.int32)

    node_count = np.count_nonzero(dilated_crop)

    node_map[dilated_crop] = np.arange(node_count)

    graph = maxflow.Graph[float](node_count, node_count * 4)
    graph.add_nodes(node_count)

    # --------------------------------------------------
    # 6. Add pairwise edges
    # --------------------------------------------------

    for y in range(h):
        for x in range(w):

            if not dilated_crop[y, x]:
                continue

            current_node = node_map[y, x]

            # Connect to right neighbor.
            if x + 1 < w and dilated_crop[y, x + 1]:

                neighbor_node = node_map[y, x + 1]

                weight = lambda_seam * (
                    gradient_difference[y, x]
                    + gradient_difference[y, x + 1]
                )

                graph.add_edge(
                    current_node,
                    neighbor_node,
                    float(weight),
                    float(weight)
                )

            # Connect to bottom neighbor.
            if y + 1 < h and dilated_crop[y + 1, x]:

                neighbor_node = node_map[y + 1, x]

                weight = lambda_seam * (
                    gradient_difference[y, x]
                    + gradient_difference[y + 1, x]
                )

                graph.add_edge(
                    current_node,
                    neighbor_node,
                    float(weight),
                    float(weight)
                )

    # --------------------------------------------------
    # 7. Add unary costs
    # --------------------------------------------------

    # A sufficiently large value represents a hard constraint.
    INF = 1e12

    # Identify the outer boundary of B.
    kernel = np.ones((3, 3), dtype=np.uint8)

    eroded = cv2.erode(
        dilated_crop.astype(np.uint8),
        kernel,
        iterations=1
    ).astype(bool)

    outer_boundary = dilated_crop & (~eroded)

    for y in range(h):
        for x in range(w):

            if not dilated_crop[y, x]:
                continue

            node = node_map[y, x]

            # Cost of assigning this pixel to patch.
            cost_patch = (
                lambda_distance * distance[y, x] / k
            )

            # Cost of assigning this pixel to original image.
            cost_original = 0.0

            # Missing pixels must use patch.
            if missing_crop[y, x]:
                cost_original = INF

            # Outer boundary must retain original image.
            if outer_boundary[y, x]:
                cost_patch = INF

            # PyMaxflow convention:
            # source side pays cap_sink;
            # sink side pays cap_source.
            #
            # Source side = original image (label 0).
            # Sink side = patch (label 1).
            graph.add_tedge(
                node,
                float(cost_patch),
                float(cost_original)
            )

    # --------------------------------------------------
    # 8. Solve min-cut
    # --------------------------------------------------

    graph.maxflow()

    patch_mask_crop = np.zeros((h, w), dtype=bool)

    for y in range(h):
        for x in range(w):

            if dilated_crop[y, x]:
                node = node_map[y, x]

                # Segment 1 means sink side, i.e. patch.
                patch_mask_crop[y, x] = (
                    graph.get_segment(node) == 1
                )

    # --------------------------------------------------
    # 9. Composite the result
    # --------------------------------------------------

    result = image.copy()
    patch_mask = np.zeros((image_h, image_w), dtype=bool)

    # Replace pixels selected from patch.
    image_region = result[y_min:y_max, x_min:x_max]
    image_region[patch_mask_crop] = patch_crop[patch_mask_crop]

    patch_mask[y_min:y_max, x_min:x_max] = patch_mask_crop

    # Identify the seam as the boundary between two labels.
    seam_mask = np.zeros((h, w), dtype=bool)

    for y in range(h):
        for x in range(w):

            if not dilated_crop[y, x]:
                continue

            if x + 1 < w and dilated_crop[y, x + 1]:
                if patch_mask_crop[y, x] != patch_mask_crop[y, x + 1]:
                    seam_mask[y, x] = True
                    seam_mask[y, x + 1] = True

            if y + 1 < h and dilated_crop[y + 1, x]:
                if patch_mask_crop[y, x] != patch_mask_crop[y + 1, x]:
                    seam_mask[y, x] = True
                    seam_mask[y + 1, x] = True

    full_seam_mask = np.zeros((image_h, image_w), dtype=bool)
    full_seam_mask[y_min:y_max, x_min:x_max] = seam_mask

    return result, patch_mask, full_seam_mask


def poisson_blending(image, patch, patch_mask, patch_origin):
    """
    Perform Poisson blending using OpenCV seamlessClone.

    Args:
        image: Original BGR image.
        patch: Candidate BGR patch.
        patch_mask: Boolean mask in original-image coordinates.
                    True indicates pixels selected from patch.
        patch_origin: (y, x), patch's top-left position in image coordinates.

    Returns:
        blended: Image after Poisson blending.
    """

    origin_y, origin_x = patch_origin

    # --------------------------------------------------
    # 1. Find the bounding box of the selected patch region
    # --------------------------------------------------

    ys, xs = np.where(patch_mask)

    if len(ys) == 0:
        raise ValueError("Patch mask is empty. Nothing to blend.")

    y_min, y_max = ys.min(), ys.max() + 1
    x_min, x_max = xs.min(), xs.max() + 1

    # --------------------------------------------------
    # 2. Extract the corresponding region from patch
    # --------------------------------------------------

    patch_y_min = y_min - origin_y
    patch_y_max = y_max - origin_y
    patch_x_min = x_min - origin_x
    patch_x_max = x_max - origin_x

    if (
        patch_y_min < 0
        or patch_x_min < 0
        or patch_y_max > patch.shape[0]
        or patch_x_max > patch.shape[1]
    ):
        raise ValueError("Selected region is outside patch boundaries.")

    source_crop = patch[
        patch_y_min:patch_y_max,
        patch_x_min:patch_x_max
    ]

    # --------------------------------------------------
    # 3. Extract the corresponding mask
    # --------------------------------------------------

    mask_crop = patch_mask[y_min:y_max, x_min:x_max]

    mask_crop = mask_crop.astype(np.uint8) * 255

    # OpenCV seamlessClone requires an 8-bit, 3-channel source
    # and a single-channel 8-bit mask.
    source_crop = source_crop.astype(np.uint8)

    # --------------------------------------------------
    # 4. Determine the center position in destination image
    # --------------------------------------------------

    center_x = (x_min + x_max - 1) // 2
    center_y = (y_min + y_max - 1) // 2

    center = (center_x, center_y)

    # --------------------------------------------------
    # 5. Perform Poisson blending
    # --------------------------------------------------

    blended = cv2.seamlessClone(
        source_crop,
        image,
        mask_crop,
        center,
        cv2.NORMAL_CLONE
    )

    return blended


def poisson_blending_spl(image, patch, patch_mask, patch_origin):
    """
    Poisson blending using a manually constructed sparse linear system.

    Guidance:
        Gradients inside Omega come from the aligned patch.

    Boundary:
        Pixels outside Omega are fixed to their original image values.

    Args:
        image: Original BGR image.
        patch: Candidate BGR patch.
        patch_mask: Boolean mask in original-image coordinates.
                    True indicates pixels selected from patch.
        patch_origin: (y, x), patch's top-left position in image coordinates.

    Returns:
        blended: Image after Poisson blending.
    """

    origin_y, origin_x = patch_origin
    image_h, image_w = image.shape[:2]

    # --------------------------------------------------
    # 1. Find unknown pixels (Omega)
    # --------------------------------------------------

    ys, xs = np.where(patch_mask)

    if len(ys) == 0:
        raise ValueError("Patch mask is empty. Nothing to blend.")

    y_min, y_max = ys.min(), ys.max() + 1
    x_min, x_max = xs.min(), xs.max() + 1

    h = y_max - y_min
    w = x_max - x_min

    omega = patch_mask[y_min:y_max, x_min:x_max]

    # --------------------------------------------------
    # 2. Extract the corresponding patch region
    # --------------------------------------------------

    patch_y_min = y_min - origin_y
    patch_y_max = y_max - origin_y
    patch_x_min = x_min - origin_x
    patch_x_max = x_max - origin_x

    if (
        patch_y_min < 0
        or patch_x_min < 0
        or patch_y_max > patch.shape[0]
        or patch_x_max > patch.shape[1]
    ):
        raise ValueError("Omega is outside patch boundaries.")

    patch_crop = patch[
        patch_y_min:patch_y_max,
        patch_x_min:patch_x_max
    ].astype(np.float64)

    image_crop = image[y_min:y_max, x_min:x_max].astype(np.float64)

    # --------------------------------------------------
    # 3. Assign an index to every unknown pixel
    # --------------------------------------------------

    node_index = np.full((h, w), -1, dtype=np.int32)

    node_index[omega] = np.arange(np.count_nonzero(omega))

    num_nodes = np.count_nonzero(omega)

    # --------------------------------------------------
    # 4. Construct sparse matrix A and right-hand side b
    # --------------------------------------------------

    A = lil_matrix((num_nodes, num_nodes), dtype=np.float64)

    # Three columns correspond to B, G, R.
    b = np.zeros((num_nodes, 3), dtype=np.float64)

    # Four-connected neighborhood.
    neighbors = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1)
    ]

    for y in range(h):
        for x in range(w):

            if not omega[y, x]:
                continue

            p = node_index[y, x]

            # Coordinates in the original image.
            global_y = y_min + y
            global_x = x_min + x

            patch_p = patch_crop[y, x]

            degree = 0

            for dy, dx in neighbors:

                ny = y + dy
                nx = x + dx

                global_ny = global_y + dy
                global_nx = global_x + dx

                # Ignore neighbors outside the image.
                if not (
                    0 <= global_ny < image_h
                    and 0 <= global_nx < image_w
                ):
                    continue

                degree += 1

                patch_q = patch_crop[ny, nx] if (
                    0 <= ny < h and 0 <= nx < w
                ) else patch[
                    global_ny - origin_y,
                    global_nx - origin_x
                ].astype(np.float64)

                # Guidance gradient: patch_p - patch_q.
                b[p] += patch_p - patch_q

                if (
                    0 <= ny < h
                    and 0 <= nx < w
                    and omega[ny, nx]
                ):
                    # q is also an unknown pixel.
                    q = node_index[ny, nx]
                    A[p, q] = -1.0

                else:
                    # q is outside Omega, so its value is fixed
                    # to the original image pixel.
                    image_q = image[
                        global_ny,
                        global_nx
                    ].astype(np.float64)

                    b[p] += image_q

            # Diagonal element.
            A[p, p] = degree

    # --------------------------------------------------
    # 5. Solve Ax = b independently for B, G and R
    # --------------------------------------------------

    A = A.tocsr()

    blended = image.copy().astype(np.float64)

    for channel in range(3):

        solution = spsolve(A, b[:, channel])

        # Write the solved values back to Omega.
        channel_crop = blended[y_min:y_max, x_min:x_max, channel]

        channel_crop[omega] = solution

    # --------------------------------------------------
    # 6. Convert back to uint8
    # --------------------------------------------------

    blended = np.clip(blended, 0, 255).astype(np.uint8)

    return blended

def process_one(index, folder, k):
    """
    Process one input image and its corresponding mask and patch.
    """

    image_path = os.path.join(folder, f"input{index}.jpg")
    mask_path = os.path.join(folder, f"input{index}_mask.jpg")
    patch_path = os.path.join(folder, f"input{index}_patch.jpg")

    # Step 1: preprocessing
    image, missing, patch = preprocess(
        image_path,
        mask_path,
        patch_path
    )

    # Step 2: extract context region B
    dilated, context, bbox = extract_context(missing, k)

    # Step 3: find the best translation
    best_dy, best_dx, best_error = find_best_translation(
        image,
        patch,
        context,
        bbox
    )

    y_min, _, x_min, _ = bbox

    # The patch origin expressed in input-image coordinates.
    patch_origin = (y_min - best_dy, x_min - best_dx)

    # Step 4: Graph Cut seam finding
    result, patch_mask, seam_mask = graph_cut(
        image=image,
        patch=patch,
        missing=missing,
        dilated=dilated,
        patch_origin=patch_origin,
        k=k
    )

    # Step 5: Poisson Blending
    blended = poisson_blending_spl(
        image=image,
        patch=patch,
        patch_mask=patch_mask,
        patch_origin=patch_origin
    )

    # Display original image, graph cut result and blend result.
    fig, axes = plt.subplots(1, 3, figsize=(22, 6))

    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original Image")

    # axes[1].imshow(patch_mask, cmap="gray")
    # axes[1].set_title("Graph Cut Mask")

    axes[1].imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    axes[1].contour(seam_mask, colors="red", linewidths=0.8)
    axes[1].set_title("Graph Cut Result")

    axes[2].imshow(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))
    axes[2].set_title("Poisson Blending")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.show()  
    

def main():
    parser = argparse.ArgumentParser(
        description="Image completion matching experiment"
    )

    parser.add_argument(
        "--index",
        type=int,
        required=True,
        help="Index of the input image (e.g. 1)"
    )

    parser.add_argument(
        "--k",
        type=int,
        default=80,
        help="Context region radius in pixels (default: 80)"
    )

    args = parser.parse_args()

    folder = "completion"

    process_one(args.index, folder, args.k)


if __name__ == "__main__":
    main()