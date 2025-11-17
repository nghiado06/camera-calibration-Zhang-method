# CAMERA CALIBRATION - ZHANG'S METHOD
This repository contains an implementation of Zhang's method for camera calibration. The method uses a set of images of a planar calibration pattern (like a chessboard) taken from different angles to estimate the intrinsic and extrinsic parameters of the camera.

## Coding Steps
1. **Image Acquisition**: Capture multiple images of a planar calibration pattern from different angles and distances.
2. **Corner Detection**: Use image processing techniques to detect the corners of the calibration pattern in each image.
3. **Homography Estimation**: Compute the homography matrix for each image using the detected corners and the known 3D coordinates of the pattern points.
4. **Intrinsic Parameter Estimation**: Use the homography matrices to estimate the intrinsic parameters of the camera.
5. **Extrinsic Parameter Estimation**: For each image, compute the extrinsic parameters (rotation and translation) using the intrinsic parameters and the homography matrix.
6. **Optimization**: Refine the estimated parameters using a non-linear optimization technique (like Levenberg-Marquardt) to minimize the reprojection error.
7. **Validation**: Validate the calibration results by checking the reprojection error and visualizing the results.

## Demo
Youtube Link: [Camera Calibration - Zhang's Method](https://youtu.be/MtGOyIEjeOo)