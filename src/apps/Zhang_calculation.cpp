#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>

using namespace cv;
using namespace std;

// Calibration data structure
struct CalibrationData
{
    Size imageSize;   // image_width, image_height
    Size boardSize;   // board_width, board_height (inner corners)
    float squareSize; // mm
    Mat cameraMatrix; // K
    Mat distCoeffs;   // distortion
};

// Load calibration parameters (intrinsics, distortion, board info) from YAML file
static bool loadCalibration(const string &filename, CalibrationData &calib)
{
    FileStorage fs(filename, FileStorage::READ);
    if (!fs.isOpened())
    {
        cerr << "[ERROR] Cannot open calibration file: " << filename << endl;
        return false;
    }

    int w = 0, h = 0, bw = 0, bh = 0;
    fs["image_width"] >> w;
    fs["image_height"] >> h;
    fs["board_width"] >> bw;  // number of inner corners (columns)
    fs["board_height"] >> bh; // number of inner corners (rows)
    fs["square_size"] >> calib.squareSize;
    fs["camera_matrix"] >> calib.cameraMatrix;
    fs["distortion_coefficients"] >> calib.distCoeffs;
    fs.release();

    calib.imageSize = Size(w, h);
    calib.boardSize = Size(bw, bh);

    if (calib.cameraMatrix.empty() || calib.distCoeffs.empty())
    {
        cerr << "[ERROR] Invalid calibration data in file.\n";
        return false;
    }

    if (calib.imageSize.width <= 0 || calib.imageSize.height <= 0)
    {
        cerr << "[ERROR] Invalid image size in calibration file.\n";
        return false;
    }

    if (calib.boardSize.width < 2 || calib.boardSize.height < 2)
    {
        cerr << "[ERROR] Invalid board size in calibration file.\n";
        return false;
    }

    // Ensure double precision
    calib.cameraMatrix.convertTo(calib.cameraMatrix, CV_64F);
    calib.distCoeffs.convertTo(calib.distCoeffs, CV_64F);

    return true;
}

// Build 3D object points for the checkerboard pattern on Z = 0 plane (world frame)
static void createObjectPoints(const CalibrationData &calib,
                               vector<Point3f> &objectPoints)
{
    objectPoints.clear();
    objectPoints.reserve(calib.boardSize.width * calib.boardSize.height);

    for (int y = 0; y < calib.boardSize.height; ++y)
    {
        for (int x = 0; x < calib.boardSize.width; ++x)
        {
            objectPoints.emplace_back(
                x * calib.squareSize,
                y * calib.squareSize,
                0.0f);
        }
    }
}

// Back-project a distorted image point (u,v) to the plane Z = 0 (world coordinates)
static bool backProjectToPlaneZ0(const Point2f &imgPoint,
                                 const Mat &cameraMatrix,
                                 const Mat &distCoeffs,
                                 const Matx33d &R, const Vec3d &t,
                                 Vec3d &worldPoint)
{
    // 1) Undistort to normalized coordinates (camera frame, z=1)
    vector<Point2f> src(1), undistortedNorm;
    src[0] = imgPoint;

    undistortPoints(src, undistortedNorm, cameraMatrix, distCoeffs);
    if (undistortedNorm.empty())
        return false;

    // Ray direction in camera coordinates
    Vec3d dir(undistortedNorm[0].x, undistortedNorm[0].y, 1.0);

    // Plane Z=0 in world:
    //   n_w = (0,0,1)
    //   X_w0 = (0,0,0)
    //   In camera coords: n_c = R * n_w, X_c0 = t
    //   Plane eq in camera coords: n_c^T X_c + d = 0, d = -n_c^T t
    Vec3d n_w(0.0, 0.0, 1.0);
    Vec3d n_c = R * n_w;
    Vec3d tvec = t;
    double d = -n_c.dot(tvec);

    double denom = n_c.dot(dir);
    if (fabs(denom) < 1e-9)
    {
        // Ray is almost parallel to the plane
        return false;
    }

    // Solve for lambda where X_c = lambda * dir lies on the plane
    double lambda = -d / denom;
    if (lambda <= 0)
    {
        // Intersection behind the camera (should not happen for visible points)
        return false;
    }

    Vec3d Xc = lambda * dir; // Point in camera frame

    // Convert to world frame: X_w = R^T (X_c - t)
    Matx33d Rt = R.t();
    Vec3d Xw = Rt * (Xc - tvec);

    worldPoint = Xw;
    return true;
}

// Process one frame: detect checkerboard, compute pose, measure one cell
static bool processFrame(const Mat &frame,
                         const CalibrationData &calib,
                         double &measuredHorizontal,
                         double &measuredVertical,
                         Mat &visOutput)
{
    measuredHorizontal = 0.0;
    measuredVertical = 0.0;
    visOutput = frame.empty() ? Mat() : frame.clone();
    if (frame.empty())
        return false;

    // Detect checkerboard corners
    vector<Point2f> corners;
    bool found = findChessboardCorners(
        frame,
        calib.boardSize,
        corners,
        CALIB_CB_ADAPTIVE_THRESH | CALIB_CB_NORMALIZE_IMAGE | CALIB_CB_FAST_CHECK);

    if (!found)
    {
        putText(visOutput, "Checkerboard not found", Point(30, 40),
                FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 0, 255), 2);
        return false;
    }

    // Refine corners
    Mat gray;
    cvtColor(frame, gray, COLOR_BGR2GRAY);
    cornerSubPix(
        gray,
        corners,
        Size(11, 11),
        Size(-1, -1),
        TermCriteria(TermCriteria::EPS + TermCriteria::MAX_ITER, 30, 0.001));

    drawChessboardCorners(visOutput, calib.boardSize, corners, found);

    // Prepare 3D object points on Z = 0
    vector<Point3f> objectPoints;
    createObjectPoints(calib, objectPoints);

    // Estimate pose (R, t) of checkerboard using PnP
    Mat rvec, tvec;
    bool ok = solvePnP(objectPoints, corners,
                       calib.cameraMatrix, calib.distCoeffs,
                       rvec, tvec);
    if (!ok)
    {
        putText(visOutput, "solvePnP failed", Point(30, 40),
                FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 0, 255), 2);
        return false;
    }

    Matx33d R;
    Rodrigues(rvec, R);
    Vec3d t(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));

    // Choose the 4 corners of the top-left cell:
    // Corner index layout (row-major):
    //   row0: 0, 1, 2, ..., boardWidth-1
    //   row1: boardWidth, boardWidth+1, ...
    // First square = corners: 0, 1, w+1, w
    if (calib.boardSize.width < 2 || calib.boardSize.height < 2)
    {
        cerr << "[ERROR] Board size too small to measure a cell.\n";
        return false;
    }

    int w = calib.boardSize.width;
    int idx0 = 0;
    int idx1 = 1;
    int idx2 = w + 1;
    int idx3 = w;

    Vec3d P0w, P1w, P2w, P3w;
    if (!backProjectToPlaneZ0(corners[idx0], calib.cameraMatrix, calib.distCoeffs, R, t, P0w))
        return false;
    if (!backProjectToPlaneZ0(corners[idx1], calib.cameraMatrix, calib.distCoeffs, R, t, P1w))
        return false;
    if (!backProjectToPlaneZ0(corners[idx2], calib.cameraMatrix, calib.distCoeffs, R, t, P2w))
        return false;
    if (!backProjectToPlaneZ0(corners[idx3], calib.cameraMatrix, calib.distCoeffs, R, t, P3w))
        return false;

    // Compute side lengths in world coordinates (millimeters)
    measuredHorizontal = norm(P1w - P0w);
    measuredVertical = norm(P3w - P0w);

    // Draw cell
    line(visOutput, corners[idx0], corners[idx1], Scalar(0, 255, 0), 2);
    line(visOutput, corners[idx1], corners[idx2], Scalar(0, 255, 0), 2);
    line(visOutput, corners[idx2], corners[idx3], Scalar(0, 255, 0), 2);
    line(visOutput, corners[idx3], corners[idx0], Scalar(0, 255, 0), 2);

    // Overlay measurement text
    char buf[256];
    snprintf(buf, sizeof(buf),
             "Cell size: H = %.2f mm, V = %.2f mm",
             measuredHorizontal, measuredVertical);

    putText(visOutput, buf, Point(30, 40),
            FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 255, 0), 2);

    return true;
}

int main()
{
    string calibFile = "calibration.yaml";
    CalibrationData calib;

    // Load calibration parameters
    if (!loadCalibration(calibFile, calib))
        return -1;

    cout << "Loaded calibration from: " << calibFile << endl;
    cout << "Image size   : " << calib.imageSize << endl;
    cout << "Board size   : " << calib.boardSize << " (inner corners)\n";
    cout << "Square size  : " << calib.squareSize << " mm" << endl;
    cout << "CameraMatrix :\n"
         << calib.cameraMatrix << endl;
    cout << "DistCoeffs   : " << calib.distCoeffs.t() << endl;

    // Open default camera (device 0)
    VideoCapture cap(0);
    if (!cap.isOpened())
    {
        cerr << "[ERROR] Could not open default camera (device 0).\n";
        return -1;
    }

    // Optionally set camera resolution to match calibration (if supported)
    if (calib.imageSize.width > 0 && calib.imageSize.height > 0)
    {
        cap.set(CAP_PROP_FRAME_WIDTH, calib.imageSize.width);
        cap.set(CAP_PROP_FRAME_HEIGHT, calib.imageSize.height);
    }

    cout << "Press ESC to exit.\n";

    int frameCount = 0;
    while (true)
    {
        Mat frame;
        cap >> frame;
        if (frame.empty())
            break;

        double hLen = 0.0, vLen = 0.0;
        Mat vis;
        bool ok = processFrame(frame, calib, hLen, vLen, vis);

        if (ok)
        {
            // Log every N frames
            if (frameCount % 30 == 0)
            {
                cout << "[INFO] Measured cell: "
                     << "H = " << hLen << " mm, "
                     << "V = " << vLen << " mm" << endl;
            }
        }

        imshow("Checkerboard Cell Measurement", vis);
        int key = waitKey(10);
        if (key == 27) // ESC
            break;

        ++frameCount;
    }

    return 0;
}
