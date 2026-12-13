import numpy as np
import cv2
import torch
from typing import Union


def contour_to_points_and_mask(
    contour: np.ndarray, image_shape: tuple
) -> tuple[np.ndarray, np.ndarray]:


    if len(contour) == 0:
        return np.zeros((0, 2), dtype=np.int32), np.zeros(image_shape, dtype=np.uint8)


    mask = np.zeros(image_shape, dtype=np.uint8)
    cv2.drawContours(mask, [contour.reshape(-1, 1, 2)], -1, 255, cv2.FILLED)


    points = np.column_stack(np.where(mask)).astype(np.int32)[:, [1, 0]]


    if len(points) == 0:
        points = np.zeros((0, 2), dtype=np.int32)

    return points, mask


def find_control_points(
    region_points: torch.Tensor,
    source_control_points: torch.Tensor,
    target_control_points: torch.Tensor,
    distance_threshold: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:


    if len(region_points) == 0 or len(source_control_points) == 0:
        return (
            torch.zeros((0, 2), device=source_control_points.device),
            torch.zeros((0, 2), device=target_control_points.device),
        )


    distances = torch.cdist(source_control_points, region_points)


    min_distances = distances.min(dim=1)[0]
    matching_indices = min_distances < distance_threshold


    return source_control_points[matching_indices], target_control_points[
        matching_indices
    ]


def interpolate_points_with_weighted_directions(
    points: torch.Tensor,
    reference_points: torch.Tensor,
    direction_vectors: torch.Tensor,
    max_reference_points: int = 100,
    num_nearest_neighbors: int = 4,
    eps: float = 1e-6,
) -> torch.Tensor:


    if len(points) == 0 or len(reference_points) == 0:
        return points


    if len(reference_points) == 1:
        return points + direction_vectors


    if len(reference_points) > max_reference_points:
        indices = torch.linspace(
            0, len(reference_points) - 1, max_reference_points
        ).long()
        reference_points = reference_points[indices]
        direction_vectors = direction_vectors[indices]


    distances = torch.cdist(points, reference_points)


    k = min(num_nearest_neighbors, len(reference_points))
    topk_distances, neighbor_indices = torch.topk(distances, k=k, dim=1, largest=False)


    weights = 1.0 / (topk_distances + eps)
    weights = weights / weights.sum(dim=1, keepdim=True)


    neighbor_directions = direction_vectors[neighbor_indices]
    weighted_directions = (weights.unsqueeze(-1) * neighbor_directions).sum(dim=1)


    interpolated_points = (points + weighted_directions).round().float()

    return interpolated_points


def get_points_within_image_bounds(
    points: torch.Tensor, image_shape: tuple[int, int]
) -> torch.Tensor:


    if len(points) == 0:
        return torch.zeros(0, dtype=torch.bool, device=points.device)


    height, width = image_shape


    x_in_bounds = (points[:, 0] >= 0) & (points[:, 0] < width)
    y_in_bounds = (points[:, 1] >= 0) & (points[:, 1] < height)


    valid_points_mask = x_in_bounds & y_in_bounds

    return valid_points_mask


def bi_warp(
    region_mask: np.ndarray,
    control_points: Union[np.ndarray, torch.Tensor],
    kernel_size: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_shape = region_mask.shape


    kernel_size = max(0, kernel_size)
    if kernel_size > 0 and kernel_size % 2 == 0:
        kernel_size += 1


    control_points = (
        torch.tensor(control_points, dtype=torch.float32, device=device)
        if not isinstance(control_points, torch.Tensor)
        else control_points
    )
    source_control_points = control_points[0:-1:2]
    target_control_points = control_points[1::2]

    combined_source_mask = np.zeros(image_shape, dtype=np.uint8)
    combined_target_mask = np.zeros(image_shape, dtype=np.uint8)
    region_mask_binary = np.where(region_mask > 0, 1, 0).astype(np.uint8)
    contour_mask = np.zeros(image_shape, dtype=np.uint8)


    contours = cv2.findContours(
        region_mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    all_source_points = []
    all_target_points = []

    for contour in contours:
        if len(contour) == 0:
            continue


        source_contour = torch.from_numpy(contour[:, 0, :]).float().to(device)
        source_region_points, source_mask = contour_to_points_and_mask(
            contour[:, 0, :], image_shape
        )
        source_mask = (source_mask > 0).astype(np.uint8)

        if len(source_region_points) == 0:
            continue

        source_region_points = torch.from_numpy(source_region_points).float().to(device)


        source, target = find_control_points(
            source_region_points, source_control_points, target_control_points
        )
        if len(source) == 0:
            continue

        directions = target - source
        target_contour = interpolate_points_with_weighted_directions(
            source_contour, source, directions
        )
        interpolated_target = interpolate_points_with_weighted_directions(
            source_region_points, source, directions
        )


        target_region_points, target_mask = contour_to_points_and_mask(
            target_contour.cpu().int().numpy(), image_shape
        )
        target_mask = (target_mask > 0).astype(np.uint8)

        if len(target_region_points) == 0:
            continue


        target_contour_np = target_contour.cpu().int().numpy()
        if kernel_size > 0:
            cv2.drawContours(contour_mask, [target_contour_np], -1, 1, kernel_size)

        target_region = torch.from_numpy(target_region_points).float().to(device)


        back_directions = source_region_points - interpolated_target
        interpolated_source = interpolate_points_with_weighted_directions(
            target_region, interpolated_target, back_directions
        )


        valid_mask = get_points_within_image_bounds(interpolated_source, image_shape)
        if valid_mask.any():
            all_source_points.append(interpolated_source[valid_mask])
            all_target_points.append(target_region[valid_mask])
            combined_source_mask = np.logical_or(
                combined_source_mask, source_mask
            ).astype(np.uint8)
            combined_target_mask = np.logical_or(
                combined_target_mask, target_mask
            ).astype(np.uint8)


    if not all_source_points:
        return (
            np.zeros((0, 2), dtype=np.int32),
            np.zeros((0, 2), dtype=np.int32),
            np.zeros(image_shape, dtype=np.uint8),
        )


    final_source = torch.cat(all_source_points).cpu().numpy().astype(np.int32)
    final_target = torch.cat(all_target_points).cpu().numpy().astype(np.int32)


    inpaint_mask = np.logical_and(
        combined_source_mask, np.logical_not(combined_target_mask)
    ).astype(np.uint8)
    if kernel_size > 0:
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        inpaint_mask = cv2.dilate(inpaint_mask, kernel)
    final_mask = np.logical_or(inpaint_mask, contour_mask).astype(np.uint8)

    return final_source, final_target, final_mask
