## Fundamental Matrix Estimation
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import cv2
import random as rd
from scipy.spatial import distance

##
## load images and match files for the first example
##

I1 = Image.open('mp5_part1_data/library1.jpg')
I2 = Image.open('mp5_part1_data/library2.jpg')
matches = np.loadtxt('mp5_part1_data/library_matches.txt')

# this is a N x 4 file where the first two numbers of each row
# are coordinates of corners in the first image and the last two
# are coordinates of corresponding corners in the second image:
# matches(i,1:2) is a point in the first image
# matches(i,3:4) is a corresponding point in the second image

N = len(matches)

##
## display two images side-by-side with matches
## this code is to help you visualize the matches, you don't need
## to use it to produce the results for the assignment
##

I3 = np.zeros((I1.size[1],I1.size[0]*2,3) )
I3[:,:I1.size[0],:] = I1
I3[:,I1.size[0]:,:] = I2
fig, ax = plt.subplots()
ax.set_aspect('equal')
ax.imshow(np.array(I3/255.0).astype(float))
ax.plot(matches[:,0],matches[:,1],  '+r')
ax.plot( matches[:,2]+I1.size[0],matches[:,3], '+r')
ax.plot([matches[:,0], matches[:,2]+I1.size[0]],[matches[:,1], matches[:,3]], 'r')
plt.show()

##
## display second image with epipolar lines reprojected
## from the first image
##

def normalize_points(x, y):
    mean_x, mean_y = np.mean(x), np.mean(y)
    mean_distance = np.mean(np.sqrt((x - mean_x)**2 + (y - mean_y)**2))
    scale = np.sqrt(2) / mean_distance
    T = np.array([[scale, 0, -scale * mean_x],
                  [0, scale, -scale * mean_y],
                  [0, 0, 1]])
    points = np.stack([x, y, np.ones_like(x)], axis=1).T
    norm_points = T @ points
    return T, norm_points[:2, :].T


def compute_residual(matches, F):
    x1 = np.vstack((matches[:, 0], matches[:, 1], np.ones(matches.shape[0])))
    x2 = np.vstack((matches[:, 2], matches[:, 3], np.ones(matches.shape[0])))

    epip_l2 = F @ x1
    epip_l1 = F.T @ x2

    d1 = np.abs(np.sum(x2 * epip_l2, axis=0)) / np.sqrt(epip_l2[0] ** 2 + epip_l2[1] ** 2)
    d2 = np.abs(np.sum(x1 * epip_l1, axis=0)) / (np.sqrt(epip_l1[0] ** 2 + epip_l1[1] ** 2) + 1e-8)

    residual = np.mean(d1 ** 2 + d2 ** 2)
    return residual, epip_l1, epip_l2

def fit_fundamental(matches, normalized=True, fprint=False):
    x1, y1, x2, y2 = matches[:, 0], matches[:, 1], matches[:, 2], matches[:, 3]

    if normalized:
        T1, norm_points1 = normalize_points(x1, y1)
        T2, norm_points2 = normalize_points(x2, y2)
        x1, y1 = norm_points1[:, 0], norm_points1[:, 1]
        x2, y2 = norm_points2[:, 0], norm_points2[:, 1]

    A = np.stack([x1 * x2, y1 * x2, x2,
                  x1 * y2, y1 * y2, y2,
                  x1, y1, np.ones_like(x1)], axis=1)

    _, _, Vt = np.linalg.svd(A)
    F = Vt[-1].reshape(3, 3)

    # 2 Rank SVD!
    U, S, Vt = np.linalg.svd(F)
    S[2] = 0
    F = U @ np.diag(S) @ Vt

    if normalized:
        F = T2.T @ F @ T1

    residual, epipolar1, epipolar2 = compute_residual(matches, F)
    if fprint:
        print(f"Residual: {residual}")
        #print(f"Epipolar lines:")
        #print("Epipolar lines in Image 1:")
        #for line in epipolar1.T:
        #    print(f"{line[0]:.3f}x + {line[1]:.3f}y + {line[2]:.3f} = 0")

        #print("Epipolar lines in Image 2:")
        #for line in epipolar2.T:
        #    print(f"{line[0]:.3f}x + {line[1]:.3f}y + {line[2]:.3f} = 0")
    return F


print("Library Evaluation:")
# first, fit fundamental matrix to the matches
F = fit_fundamental(matches, False, True) # this is a function that you should write
M = np.c_[matches[:,0:2], np.ones((N,1))].transpose()
L1 = np.matmul(F, M).transpose() # transform points from
# the first image to get epipolar lines in the second image

print("Fundamental matrix:")
print(F)

# find points on epipolar lines L closest to matches(:,3:4)
l = np.sqrt(L1[:,0]**2 + L1[:,1]**2)
L = np.divide(L1,np.kron(np.ones((3,1)),l).transpose())# rescale the line
pt_line_dist = np.multiply(L, np.c_[matches[:,2:4], np.ones((N,1))]).sum(axis = 1)
closest_pt = matches[:,2:4] - np.multiply(L[:,0:2],np.kron(np.ones((2,1)), pt_line_dist).transpose())

#print("Closest points:")
#print(closest_pt)

# find endpoints of segment on epipolar line (for display purposes)
pt1 = closest_pt - np.c_[L[:,1], -L[:,0]]*10# offset from the closest point is 10 pixels
pt2 = closest_pt + np.c_[L[:,1], -L[:,0]]*10

# display points and segments of corresponding epipolar lines
fig, ax = plt.subplots()
ax.set_aspect('equal')
ax.imshow((np.array(I2)/255.0).astype(float))
ax.plot(matches[:,2],matches[:,3],  '+r')
ax.plot([matches[:,2], closest_pt[:,0]],[matches[:,3], closest_pt[:,1]], 'r')
ax.plot([pt1[:,0], pt2[:,0]],[pt1[:,1], pt2[:,1]], 'g')
plt.show()


## Camera Calibration

def evaluate_points(M, points_2d, points_3d):
    N = len(points_3d)
    points_3d = np.hstack((points_3d, np.ones((N, 1))))
    points_3d_proj = np.dot(M, points_3d.T).T
    u = points_3d_proj[:, 0] / points_3d_proj[:, 2]
    v = points_3d_proj[:, 1] / points_3d_proj[:, 2]
    residual = np.sum(np.hypot(u-points_2d[:, 0], v-points_2d[:, 1]))
    points_3d_proj = np.hstack((u[:, np.newaxis], v[:, np.newaxis]))
    return points_3d_proj, residual

def projection_matrix(points_2d, points_3d):
    assert points_2d.shape[0] == points_3d.shape[0], "# of points doesn't match"
    num_points = points_2d.shape[0]
    points_3d_h = np.hstack((points_3d, np.ones((num_points, 1))))

    A = []
    for i in range(num_points):
        X, Y, Z, W = points_3d_h[i]
        u, v = points_2d[i]
        A.append([X, Y, Z, W, 0, 0, 0, 0, -u*X, -u*Y, -u*Z, -u])
        A.append([0, 0, 0, 0, X, Y, Z, W, -v*X, -v*Y, -v*Z, -v])

    A = np.array(A)
    _, _, Vt = np.linalg.svd(A)
    M = Vt[-1].reshape(3, 4)
    return M

print("------------------------------------------------------------------------")
print(f"Lab fundamental and projection:")
lab_img1 = Image.open('mp5_part1_data/lab1.jpg')
lab_img2 = Image.open('mp5_part1_data/lab2.jpg')

lab_points_2d = np.loadtxt('mp5_part1_data/lab_matches.txt')
lab_points_3d = np.loadtxt('mp5_part1_data/lab_3d.txt')

lab_N = len(lab_points_2d)
lab_img3 = np.zeros((lab_img1.size[1],lab_img1.size[0]*2,3) )
lab_img3[:,:lab_img1.size[0],:] = lab_img1
lab_img3[:,lab_img1.size[0]:,:] = lab_img2
fig, ax = plt.subplots()
ax.set_aspect('equal')
ax.imshow(np.array(lab_img3/255.0).astype(float))
ax.plot(lab_points_2d[:,0], lab_points_2d[:,1],  '+r')
ax.plot( lab_points_2d[:,2]+lab_img1.size[0], lab_points_2d[:,3], '+r')
ax.plot([lab_points_2d[:,0], lab_points_2d[:,2]+lab_img1.size[0]],[lab_points_2d[:,1], lab_points_2d[:,3]], 'r')
plt.show()

# first, fit fundamental matrix to the matches
lab_F = fit_fundamental(lab_points_2d, False, True) # this is a function that you should write
lab_M = np.c_[lab_points_2d[:,0:2], np.ones((lab_N,1))].transpose()
lab_L1 = np.matmul(lab_F, lab_M).transpose() # transform points from
# the first image to get epipolar lines in the second image

print("Fundamental matrix:")
print(lab_F)

# find points on epipolar lines L closest to matches(:,3:4)
lab_l = np.sqrt(lab_L1[:,0]**2 + lab_L1[:,1]**2)
lab_L = np.divide(lab_L1,np.kron(np.ones((3,1)),lab_l).transpose())# rescale the line
lab_pt_line_dist = np.multiply(lab_L, np.c_[lab_points_2d[:,2:4], np.ones((lab_N,1))]).sum(axis = 1)
lab_closest_pt = lab_points_2d[:,2:4] - np.multiply(lab_L[:,0:2],np.kron(np.ones((2,1)), lab_pt_line_dist).transpose())

#print("Closest points:")
#print(lab_closest_pt)

# find endpoints of segment on epipolar line (for display purposes)
lab_pt1 = lab_closest_pt - np.c_[lab_L[:,1], -lab_L[:,0]]*10# offset from the closest point is 10 pixels
lab_pt2 = lab_closest_pt + np.c_[lab_L[:,1], -lab_L[:,0]]*10

# display points and segments of corresponding epipolar lines
fig, ax = plt.subplots()
ax.set_aspect('equal')
ax.imshow((np.array(lab_img2)/255.0).astype(float))
ax.plot(lab_points_2d[:,2],lab_points_2d[:,3],  '+r')
ax.plot([lab_points_2d[:,2], lab_closest_pt[:,0]],[lab_points_2d[:,3], lab_closest_pt[:,1]], 'r')
ax.plot([lab_pt1[:,0], lab_pt2[:,0]],[lab_pt1[:,1], lab_pt2[:,1]], 'g')
plt.show()


lab_proj_m1 = projection_matrix(lab_points_2d[:,0:2], lab_points_3d)
lab_proj_m2 = projection_matrix(lab_points_2d[:,2:4], lab_points_3d)

lab_point_eval1, lab_residual1 = evaluate_points(lab_proj_m1, lab_points_2d[:,0:2], lab_points_3d)
lab_point_eval2, lab_residual2 = evaluate_points(lab_proj_m2, lab_points_2d[:,2:4], lab_points_3d)

def square_distance(points_2d, projected_points_2d):
    squared_distances = np.sum((points_2d - projected_points_2d) ** 2, axis=1)
    mean_squared_distance = np.mean(squared_distances)
    return squared_distances, mean_squared_distance

lab_squared_distances1, lab_mean_squared_distance1 = square_distance(lab_points_2d[:,0:2], lab_point_eval1)
lab_squared_distances2, lab_mean_squared_distance2 = square_distance(lab_points_2d[:,2:4], lab_point_eval2)


print(f"View 1 evaluation:")
print("Projection matrix:")
print(lab_proj_m1)
print(f"Residual: {lab_residual1}")
#print(f"Points square distances: {lab_squared_distances1}")
print(f"Points mean square distance: {lab_mean_squared_distance1}")

print(f"View 2 evaluation:")
print("Projection matrix:")
print(lab_proj_m2)
print(f"Residual: {lab_residual2}")
#print(f"Points square distances: {lab_squared_distances2}")
print(f"Points mean square distance: {lab_mean_squared_distance2}")


## Camera Centers

def camera_centre(M):
    _, _, Vt = np.linalg.svd(M)
    centre_homogeneous = Vt[-1]
    centre = centre_homogeneous[:3] / centre_homogeneous[3]

    return centre

lab_camera1 = camera_centre(lab_proj_m1)
lab_camera2 = camera_centre(lab_proj_m2)

lib_proj_m1 = np.loadtxt('./mp5_part1_data/library1_camera.txt')
lib_proj_m2 = np.loadtxt('./mp5_part1_data/library2_camera.txt')
lib_camera1 = camera_centre(lib_proj_m1)
lib_camera2 = camera_centre(lib_proj_m2)


print("---------------------------------------------------------------------")
print("Camera Centres:")
print('\n')
print(f"Lab camera 1 centre:")
print(lab_camera1)
print(f"Lab camera 2 centre:")
print(lab_camera2)
print('\n')
print("Library camera 1 centre:")
print(lib_camera1)
print("Library camera 2 centre:")
print(lib_camera2)

## Triangulation

def triangulate_linear(points_2d_1, points_2d_2, P1, P2):
    num_points = points_2d_1.shape[0]
    points_3d = []

    for i in range(num_points):
        x1, y1 = points_2d_1[i]
        x2, y2 = points_2d_2[i]
        A = np.array([
            x1 * P1[2] - P1[0],
            y1 * P1[2] - P1[1],
            x2 * P2[2] - P2[0],
            y2 * P2[2] - P2[1]
        ])
        _, _, Vt = np.linalg.svd(A)
        X_homogeneous = Vt[-1]
        X = X_homogeneous[:3] / X_homogeneous[3]
        points_3d.append(X)

    points_3d = np.array(points_3d)

    projected_1 = (P1 @ np.hstack((points_3d, np.ones((num_points, 1)))).T).T
    projected_2 = (P2 @ np.hstack((points_3d, np.ones((num_points, 1)))).T).T

    projected_1 = projected_1[:, :2] / projected_1[:, 2, np.newaxis]
    projected_2 = projected_2[:, :2] / projected_2[:, 2, np.newaxis]

    residuals_1 = np.sum((points_2d_1 - projected_1) ** 2, axis=1)
    residuals_2 = np.sum((points_2d_2 - projected_2) ** 2, axis=1)
    return points_3d, residuals_1, residuals_2

lab_triang_points_3d, lab_triang_resid1, lab_triang_resid2 = triangulate_linear(
    lab_points_2d[:, 0:2], lab_points_2d[:, 2:4], lab_proj_m1, lab_proj_m2)

#print("-------------------------------------------------------------------")
#print(f"Lab triangulation evaluation:")
#print(f"View 1 residuals:")
#print(lab_triang_resid1)
#print(f"View 2 residuals:")
#print(lab_triang_resid2)
#print(f"Triangulated 3D points:")
#print(lab_triang_points_3d)
#print("\n")

lib_triang_points_3d, lib_triang_resid1, lib_triang_resid2 = triangulate_linear(
    matches[:, 0:2], matches[:, 2:4], lib_proj_m1, lib_proj_m2)
#print("--------------------------------------------------------------------")
#print(f"Lib triangulation evaluation:")
#print(f"View 1 residuals:")
#print(lib_triang_resid1)
#print(f"View 2 residuals:")
#print(lib_triang_resid2)
#print(f"Triangulated 3D points:")
#print(lib_triang_points_3d)

#print("-------------------------------------------------------------------")

def plot_3d_camera_and_points(camera1, camera2, points_3d):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(camera1[0], camera1[1], camera1[2], c='r', s=100, label='Camera 1 Center')
    ax.scatter(camera2[0], camera2[1], camera2[2], c='b', s=100, label='Camera 2 Center')
    ax.scatter(points_3d[:, 0], points_3d[:, 1], points_3d[:, 2], c='g', s=10, label='Triangulated Points')
    ax.plot([0, camera1[0]], [0, camera1[1]], [0, camera1[2]], 'r--', label='Camera 1 Line')
    ax.plot([0, camera2[0]], [0, camera2[1]], [0, camera2[2]], 'b--', label='Camera 2 Line')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('3D Visualization of Camera Centers and Triangulated Points')
    ax.legend()
    ax.set_box_aspect([1, 1, 1])
    plt.show()

plot_3d_camera_and_points(lab_camera1, lab_camera2, lab_triang_points_3d)
plot_3d_camera_and_points(lib_camera1, lib_camera2, lib_triang_points_3d)


# Fundamental matrix estimation without ground-truth matches

# Provided code for plotting inlier matches between two images (assignment 3)
def plot_inlier_matches(ax, img1, img2, inliers):
    """
    Plot the matches between two images according to the matched keypoints
    :param ax: plot handle
    :param img1: left image
    :param img2: right image
    :inliers: x,y in the first image and x,y in the second image (Nx4)
    """
    res = np.hstack([img1, img2])
    ax.set_aspect('equal')
    ax.imshow(res, cmap='gray')

    ax.plot(inliers[:, 0], inliers[:, 1], '+r')
    ax.plot(inliers[:, 2] + img1.shape[1], inliers[:, 3], '+r')
    ax.plot([inliers[:, 0], inliers[:, 2] + img1.shape[1]],
            [inliers[:, 1], inliers[:, 3]], 'r', linewidth=0.4)
    ax.axis('off')

# Usage:
# fig, ax = plt.subplots(figsize=(20,10))
# plot_inlier_matches(ax, img1, img2, computed_inliers)


# reference: Rojas_Pelliccia_Maximo_a3_p1.py

def sift_descriptors(greyimg1, greyimg2):
    sift = cv2.SIFT_create()
    kpts1, desc1 = sift.detectAndCompute(greyimg1, None)
    kpts2, desc2 = sift.detectAndCompute(greyimg2, None)

    return kpts1, desc1, kpts2, desc2

def find_matches(dist, kp1, kp2, val):
    to_ret = []
    h, w = dist.shape
    kp1 = np.array(kp1)
    kp2 = np.array(kp2)
    for i in range(h):
        for j in range(w):
            if dist[i][j] <= val:
                aux = list(kp1[i].pt + kp2[j].pt)
                to_ret.append(aux)
    to_ret = np.array(to_ret)
    return to_ret

# adapted from Rojas_Pelliccia_Maximo_a3_p1.py to fit the fundamental matrix
def calc_ransac(points, iters, threshold):
    inlier_count = 0
    best_fundamental = None
    best_inliers = None

    for _ in range(iters):
        sample = rd.sample(range(points.shape[0]), 8)
        sampled_points = points[sample]

        F = fit_fundamental(sampled_points, True, False)  # Define calc_fundamental_normalized

        # 2 rank constraint SVD
        U, S, Vt = np.linalg.svd(F)
        S[-1] = 0
        F = U @ np.diag(S) @ Vt

        errors = np.zeros(points.shape[0])
        for i in range(points.shape[0]):
            p1 = np.append(points[i][:2], 1)
            p2 = np.append(points[i][2:], 1)

            # Epipolar constraint
            errors[i] = abs(p2.T @ F @ p1)

        inliers = np.where(errors < threshold)[0]
        if len(inliers) > inlier_count:
            inlier_count = len(inliers)
            best_fundamental = F
            best_inliers = points[inliers]

    inlier_residual = 0
    if inlier_count > 0:
        for i in range(len(best_inliers)):
            p1 = np.append(best_inliers[i][:2], 1)
            p2 = np.append(best_inliers[i][2:], 1)
            inlier_residual += abs(p2.T @ best_fundamental @ p1)
        inlier_residual /= len(best_inliers)

    #print("Average inlier residual: ", inlier_residual)
    #print("Number of inliers: ", inlier_count)

    return best_fundamental, best_inliers, inlier_residual, inlier_count


gaudi1_img = cv2.imread('mp5_part1_data/gaudi1.jpg', cv2.IMREAD_GRAYSCALE)
gaudi2_img = cv2.imread('mp5_part1_data/gaudi2.jpg', cv2.IMREAD_GRAYSCALE)
gaudi_img2 = Image.open('mp5_part1_data/gaudi2.jpg')

house1_img = cv2.imread('mp5_part1_data/house1.jpg', cv2.IMREAD_GRAYSCALE)
house2_img = cv2.imread('mp5_part1_data/house2.jpg', cv2.IMREAD_GRAYSCALE)
house_img2 = Image.open('mp5_part1_data/house2.jpg')

gaudi1_kpts, gaudi1_desc, gaudi2_kpts, gaudi2_desc = sift_descriptors(gaudi1_img, gaudi2_img)
house1_kpts, house1_desc, house2_kpts, house2_desc = sift_descriptors(house1_img, house2_img)

gaudi_eucl_distance = distance.cdist(gaudi1_desc, gaudi2_desc, 'sqeuclidean')
house_eucl_distance = distance.cdist(house1_desc, house2_desc, 'sqeuclidean')

gaudi_matches = find_matches(gaudi_eucl_distance, gaudi1_kpts, gaudi2_kpts, 10000)
house_matches = find_matches(house_eucl_distance, house1_kpts, house2_kpts, 10000)

fig, ax = plt.subplots(figsize=(20, 10))
plot_inlier_matches(ax, gaudi1_img, gaudi2_img, gaudi_matches)
plt.show()

fig, ax = plt.subplots(figsize=(20, 10))
plot_inlier_matches(ax, house1_img, house2_img, house_matches)
plt.show()

gaudi_ransac, gaudi_inliers, gaudi_inlier_residual, gaudi_inlier_count = calc_ransac(gaudi_matches, 1000, 0.2)

fig, ax = plt.subplots(figsize=(20, 10))
plot_inlier_matches(ax, gaudi1_img, gaudi2_img, gaudi_inliers)
plt.show()

print("Gaudi images evaluation:")
print(f"Inlier residual: {gaudi_inlier_residual}")
print(f"Inlier count: {gaudi_inlier_count}")

house_ransac, house_inliers, house_inlier_residual, house_inlier_count = calc_ransac(house_matches, 1000, 0.2)

fig, ax = plt.subplots(figsize=(20, 10))
plot_inlier_matches(ax, house1_img, house2_img, house_inliers)
plt.show()

print("House images evaluation:")
print(f"Inlier residual: {house_inlier_residual}")
print(f"Inlier count: {house_inlier_count}")

gaudi_N = len(gaudi_inliers)

# first, fit fundamental matrix to the matches
gaudi_F = fit_fundamental(gaudi_inliers, True, False) # this is a function that you should write
gaudi_M = np.c_[gaudi_inliers[:,0:2], np.ones((gaudi_N,1))].transpose()
gaudi_L1 = np.matmul(gaudi_F, gaudi_M).transpose() # transform points from
# the first image to get epipolar lines in the second image

# find points on epipolar lines L closest to matches(:,3:4)
gaudi_l = np.sqrt(gaudi_L1[:,0]**2 + gaudi_L1[:,1]**2)
gaudi_L = np.divide(gaudi_L1,np.kron(np.ones((3,1)),gaudi_l).transpose())# rescale the line
gaudi_pt_line_dist = np.multiply(gaudi_L, np.c_[gaudi_inliers[:,2:4], np.ones((gaudi_N,1))]).sum(axis = 1)
gaudi_closest_pt = gaudi_inliers[:,2:4] - np.multiply(gaudi_L[:,0:2],np.kron(np.ones((2,1)), gaudi_pt_line_dist).transpose())

# find endpoints of segment on epipolar line (for display purposes)
gaudi_pt1 = gaudi_closest_pt - np.c_[gaudi_L[:,1], -gaudi_L[:,0]]*10# offset from the closest point is 10 pixels
gaudi_pt2 = gaudi_closest_pt + np.c_[gaudi_L[:,1], -gaudi_L[:,0]]*10

# display points and segments of corresponding epipolar lines
fig, ax = plt.subplots()
ax.set_aspect('equal')
ax.imshow((np.array(gaudi_img2)/255.0).astype(float))
ax.plot(gaudi_inliers[:,2],gaudi_inliers[:,3],  '+r')
ax.plot([gaudi_inliers[:,2], gaudi_closest_pt[:,0]],[gaudi_inliers[:,3], gaudi_closest_pt[:,1]], 'r')
ax.plot([gaudi_pt1[:,0], gaudi_pt2[:,0]],[gaudi_pt1[:,1], gaudi_pt2[:,1]], 'g')
plt.show()

house_N = len(house_inliers)
# first, fit fundamental matrix to the matches
house_F = fit_fundamental(house_inliers, True, False) # this is a function that you should write
house_M = np.c_[house_inliers[:,0:2], np.ones((house_N,1))].transpose()
house_L1 = np.matmul(house_F, house_M).transpose() # transform points from
# the first image to get epipolar lines in the second image

# find points on epipolar lines L closest to matches(:,3:4)
house_l = np.sqrt(house_L1[:,0]**2 + house_L1[:,1]**2)
house_L = np.divide(house_L1,np.kron(np.ones((3,1)),house_l).transpose())# rescale the line
house_pt_line_dist = np.multiply(house_L, np.c_[house_inliers[:,2:4], np.ones((house_N,1))]).sum(axis = 1)
house_closest_pt = house_inliers[:,2:4] - np.multiply(house_L[:,0:2],np.kron(np.ones((2,1)), house_pt_line_dist).transpose())

# find endpoints of segment on epipolar line (for display purposes)
house_pt1 = house_closest_pt - np.c_[house_L[:,1], -house_L[:,0]]*10# offset from the closest point is 10 pixels
house_pt2 = house_closest_pt + np.c_[house_L[:,1], -house_L[:,0]]*10

# display points and segments of corresponding epipolar lines
fig, ax = plt.subplots()
ax.set_aspect('equal')
ax.imshow((np.array(house_img2)/255.0).astype(float))
ax.plot(house_inliers[:,2],house_inliers[:,3],  '+r')
ax.plot([house_inliers[:,2], house_closest_pt[:,0]],[house_inliers[:,3], house_closest_pt[:,1]], 'r')
ax.plot([house_pt1[:,0], house_pt2[:,0]],[house_pt1[:,1], house_pt2[:,1]], 'g')
plt.show()
