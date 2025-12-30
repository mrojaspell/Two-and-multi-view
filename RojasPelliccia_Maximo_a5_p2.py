import numpy as np
import matplotlib.pyplot as plt

D = np.loadtxt('./factorization_data/measurement_matrix.txt')
means = np.mean(D, axis=1, keepdims=True)
norm_D = D - means

U, W, Vt = np.linalg.svd(norm_D, full_matrices=False)
U3 = U[:, :3]
W3 = np.diag(W[:3])
V3 = Vt[:3, :].T

M = U3 @ np.sqrt(W3)
S = np.sqrt(W3) @ V3.T

views = M.shape[0] // 2
L = np.zeros((3, 3))
for i in range(views):
    Mi = M[2*i:2*i+2, :]
    L += Mi.T @ Mi

Q = np.linalg.cholesky(L).T
M = M @ Q
S = np.linalg.inv(Q) @ S

print("Q matrix:")
print(Q)

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(S[0, :], S[1, :], S[2, :], c='blue', marker='o')
ax.set_title("30, 45")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.view_init(elev=30, azim=45)
plt.show()

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(S[0, :], S[1, :], S[2, :], c='blue', marker='o')
ax.set_title("-30, 45")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.view_init(elev=-30, azim=45)
plt.show()

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(S[0, :], S[1, :], S[2, :], c='blue', marker='o')
ax.set_title("0, 0")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.view_init(elev=0, azim=0)
plt.show()

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(S[0, :], S[1, :], S[2, :], c='blue', marker='o')
ax.set_title("0, 180")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.view_init(elev=0, azim=180)
plt.show()

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(S[0, :], S[1, :], S[2, :], c='blue', marker='o')
ax.set_title("0, 90")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.view_init(elev=0, azim=90)
plt.show()

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(S[0, :], S[1, :], S[2, :], c='blue', marker='o')
ax.set_title("90, 90")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.view_init(elev=90, azim=90)
plt.show()

reproj_D = M @ S

# Compute residuals
residuals = np.linalg.norm(norm_D - reproj_D, axis=0)**2
total_residual = np.sum(residuals)

# Plot observed vs reprojected points for 3 frames
frames = [0, 45, 90]
for frame in frames:
    plt.scatter(norm_D[2*frame, :], norm_D[2*frame+1, :], c='blue', label='Observed')
    plt.scatter(reproj_D[2*frame, :], reproj_D[2*frame+1, :], c='red', label='Reprojected', alpha=0.7)
    plt.title(f"Frame {frame}")
    plt.legend()
    plt.show()

# Plot residual per frame
per_frame_residual = np.linalg.norm(norm_D - reproj_D, axis=1)**2
plt.plot(per_frame_residual, label='Residual per Frame')
plt.xlabel("Frame Number")
plt.ylabel("Residual")
plt.title("Residual per Frame")
plt.legend()
plt.show()

print("Total Residual:", total_residual)