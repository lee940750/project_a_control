from pathlib import Path
import numpy as np
import cv2
from tm_gai.camera import Intrinsic


# define calib info path
# MANUALLY EDIT
PATH_CALIB_INFO = './gai_parameter/calibration_info'

# define the image points path
# MANUALLY EDIT
PATH_ENV_INFO = './gai_parameter/environment_info'

# define the pattern center's real-world coordinate using the TM robot, value in mm
# MANUALLY EDIT
global WORLD_POINTS

# WORLD_POINTS = [[431.92, -447.76, 215.29],	# point 0
#                 [432.30, -387.63, 215.72],	# point 1
#                 [432.56, -327.33, 215.99],	# point 2
#                 [341.82, -447.86, 215.47],	# point 3
#                 [342.42, -387.85, 215.87],	# point 4	
#                 [342.04, -327.24, 215.80],	# point 5
#                 [251.63, -447.55, 215.73],	# point 6
#                 [251.59, -387.21, 215.99],	# point 7	
#                 [251.60, -327.42, 216.24]]	# point 8

# WORLD_POINTS = [[464.40, -446.99, 216.58],	# point 0
#                 [464.40, -386.94, 216.58],	# point 1
#                 [464.39, -326.88, 216.58],	# point 2
#                 [374.62, -446.99, 216.58],	# point 3
#                 [374.62, -386.94, 216.58],	# point 4	
#                 [374.62, -326.88, 216.58],	# point 5
#                 [284.83, -446.99, 216.58],	# point 6
#                 [284.83, -386.94, 216.58],	# point 7	
#                 [284.83, -326.88, 216.58]]	# point 8-4284


WORLD_POINTS = [[383.655, -440.545, 186.745],	# point 0
                [293.630, -440.040, 186.640],	# point 1
                [473.680, -441.050, 186.850],	# point 2
                [293.955, -379.840, 188.135],	# point 3
                [383.963, -380.220, 188.428],	# point 4	
                [473.970, -380.600, 188.720],	# point 5
                [294.280, -319.640, 189.630],	# point 6
                [474.260, -320.150, 190.590],	# point 8-4284
                [384.270, -319.895, 190.110]]	# point 7	


IMAGE_POINTS = None

def main():
    global WORLD_POINTS
    print('>>> Loading Calibration Info...')
    calib_info = Intrinsic(PATH_CALIB_INFO, 640, 480)

    print('>>>> Loading Image and Real-world Points...')
    WORLD_POINTS = np.array(WORLD_POINTS, dtype=np.float32)
    IMAGE_POINTS = np.load(str(Path(PATH_ENV_INFO) / 'image_coord.npy'))

    print('>>>> Solving PnP...')
    ret, rvec1, tvec1 = cv2.solvePnP(WORLD_POINTS, IMAGE_POINTS, calib_info.mat_cam_new, calib_info.dist_coeff)
    # compute rotation matrix
    mat_R, mat_jacob = cv2.Rodrigues(rvec1)
    # compute Rt matrix
    mat_Rt = np.column_stack((mat_R, tvec1))
    # compute projection matrix
    mat_P = calib_info.mat_cam_new.dot(mat_Rt)

    print('>>>> Estimate Scaling Factor...')
    s_arr = np.array([0], dtype=np.float32)
    s_describe = np.array([0] * len(WORLD_POINTS), dtype=np.float32)

    for i in range(0, len(WORLD_POINTS)):
        if i == 0:
            print(f'IMAGE CENTER')
        else:
            print(f'POINT #{i-1}')

        print("Forward: From World Points, Find Image Pixel...")
        XYZ1 = np.array(
            [[WORLD_POINTS[i, 0], WORLD_POINTS[i, 1], WORLD_POINTS[i, 2], 1]],
            dtype=np.float32
        ).T
        suv1 = mat_P.dot(XYZ1)
        s = suv1[2, 0]
        uv1 = suv1 / s
        print(f'Scaling Factor: {s}')
        s_arr = np.array([s / len(WORLD_POINTS) + s_arr[0]], dtype=np.float32)
        s_describe[i] = s

        print("Solve: From Image Pixels, find World Points...")
        uv1_ = np.array(
            [[IMAGE_POINTS[i, 0], IMAGE_POINTS[i, 1], 1]],
            dtype=np.float32
        ).T
        suv1_ = s * uv1_
        print("Get camera coordinates, multiply by inverse Camera Matrix, subtract tvec1")
        xyz_c = calib_info.mat_cam_new_inv.dot(suv1_) - tvec1
        mat_R_inv = np.linalg.inv(mat_R)
        XYZ_ = mat_R_inv.dot(xyz_c)
        print(f'XYZ: {XYZ_}')

    s_mean, s_std = np.mean(s_describe), np.std(s_describe)
    print('Result')
    print(f'Mean: {s_mean}')
    print(f'Std: {s_std}')
    print(">>>>>> S Error by Point")
    for i in range(len(WORLD_POINTS)):
        if i == 0:
            print(f'IMAGE CENTER')
        else:
            print(f'POINT #{i - 1}')
        print(f'S: {s_describe[i]} Mean: {s_mean} Error: {s_describe[i] - s_mean}')

    print('>>>> Saving to file....')

    np.save(str(Path(PATH_CALIB_INFO) / 'tvec1.npy'), tvec1)
    np.save(str(Path(PATH_CALIB_INFO) / 'rvec1.npy'), rvec1)
    np.save(str(Path(PATH_CALIB_INFO) / 'rotation_matrix.npy'), mat_R)
    np.save(str(Path(PATH_CALIB_INFO) / 'extrinsic_matrix.npy'), mat_Rt)
    np.save(str(Path(PATH_CALIB_INFO) / 'projection_matrix.npy'), mat_P)
    np.save(str(Path(PATH_CALIB_INFO) / 'scaling_factor.npy'), s_arr)


if __name__ == '__main__':
    main()
