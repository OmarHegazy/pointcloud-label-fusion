def frustum_culling(points, pose, fx, fy, cx, cy, image_width, image_height, frustum_near_plane=0.01, frustum_far_plane=20):
    points_homogeneous = np.hstack([points, np.ones((points.shape[0], 1))])
    points_camera = (np.linalg.inv(pose) @ points_homogeneous.T).T

    points_proj = points_camera[:, :3] / points_camera[:, 2:3]
    points_pixel = np.zeros_like(points_proj)
    points_pixel[:, 0] = points_proj[:, 0] * fx + cx
    points_pixel[:, 1] = points_proj[:, 1] * fy + cy
    points_pixel[:, 2] = points_camera[:, 2]
    
    in_frustum_mask = (points_pixel[:, 2] > frustum_near_plane) & (points_pixel[:, 2] < frustum_far_plane) # Z bound
    in_frustum_mask &= (points_pixel[:, 0] >= 0) & (points_pixel[:, 0] < image_width) # X bound
    in_frustum_mask &= (points_pixel[:, 1] >= 0) & (points_pixel[:, 1] < image_height) # Y bound

    return in_frustum_mask, points_pixel, points_camera

