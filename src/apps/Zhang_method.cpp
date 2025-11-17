#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>

using namespace cv;
using namespace std;

// Configuration for calibration
struct CalibrationConfig
{
    Size boardSize;   // inner corners (columns, rows)
    float squareSize; // size of one square edge in millimeters
    bool showCorners; // show detected corners while capturing
};

// Create 3D points for one view of the checkerboard (Z = 0 plane)
static void createObjectPoints(const CalibrationConfig &cfg,
                               vector<Point3f> &objectPointsPerView)
{
    objectPointsPerView.clear();
    objectPointsPerView.reserve(cfg.boardSize.width * cfg.boardSize.height);

    for (int y = 0; y < cfg.boardSize.height; ++y)
    {
        for (int x = 0; x < cfg.boardSize.width; ++x)
        {
            objectPointsPerView.emplace_back(
                x * cfg.squareSize,
                y * cfg.squareSize,
                0.0f);
        }
    }
}

int main()
{
    // ---------------- Configuration ----------------
    CalibrationConfig cfg;
    cfg.boardSize = Size(9, 6); // number of inner corners (columns, rows)
    cfg.squareSize = 24.8f;     // mm per square
    cfg.showCorners = true;

    // Open default camera (index 0)
    VideoCapture cap(0);
    if (!cap.isOpened())
    {
        cerr << "[ERROR] Failed to open camera.\n";
        return -1;
    }

    cout << "Camera opened.\n";
    cout << "Instructions:\n";
    cout << "  - Show the checkerboard in front of the camera.\n";
    cout << "  - Press 'c' to capture the current view (if corners are detected).\n";
    cout << "  - Press 'q' or ESC to finish capturing and run calibration.\n\n";

    vector<vector<Point2f>> allImagePoints;
    vector<vector<Point3f>> allObjectPoints;
    Size imageSize;

    // Pre-create 3D object points for one board view
    vector<Point3f> objectPointsPerView;
    createObjectPoints(cfg, objectPointsPerView);

    Mat frame, gray;
    int capturedCount = 0;

    while (true)
    {
        cap >> frame;
        if (frame.empty())
        {
            cerr << "[ERROR] Empty frame captured. Stopping.\n";
            break;
        }

        // Store image size (only once)
        if (imageSize.empty())
            imageSize = frame.size();

        cvtColor(frame, gray, COLOR_BGR2GRAY);

        // Try to find chessboard corners on the current frame
        vector<Point2f> corners;
        bool found = findChessboardCorners(
            gray,
            cfg.boardSize,
            corners,
            CALIB_CB_ADAPTIVE_THRESH |
                CALIB_CB_NORMALIZE_IMAGE |
                CALIB_CB_FAST_CHECK);

        if (found)
        {
            // Refine corner locations
            cornerSubPix(
                gray,
                corners,
                Size(11, 11),
                Size(-1, -1),
                TermCriteria(TermCriteria::EPS + TermCriteria::MAX_ITER, 30, 0.001));

            if (cfg.showCorners)
            {
                Mat display = frame.clone();
                drawChessboardCorners(display, cfg.boardSize, corners, found);

                putText(display,
                        "Corners detected. Press 'c' to capture this view.",
                        Point(20, 30),
                        FONT_HERSHEY_SIMPLEX, 0.7,
                        Scalar(0, 255, 0), 2);

                putText(display,
                        "Captured views: " + to_string(capturedCount),
                        Point(20, 60),
                        FONT_HERSHEY_SIMPLEX, 0.7,
                        Scalar(0, 255, 255), 2);

                imshow("Camera - Chessboard Detection", display);
            }
            else
            {
                imshow("Camera - Chessboard Detection", frame);
            }
        }
        else
        {
            // No board detected on this frame
            Mat display = frame.clone();
            putText(display,
                    "No chessboard detected.",
                    Point(20, 30),
                    FONT_HERSHEY_SIMPLEX, 0.7,
                    Scalar(0, 0, 255), 2);

            putText(display,
                    "Show the checkerboard and press 'c' to capture.",
                    Point(20, 60),
                    FONT_HERSHEY_SIMPLEX, 0.7,
                    Scalar(0, 255, 255), 2);

            putText(display,
                    "Captured views: " + to_string(capturedCount),
                    Point(20, 90),
                    FONT_HERSHEY_SIMPLEX, 0.7,
                    Scalar(255, 255, 0), 2);

            imshow("Camera - Chessboard Detection", display);
        }

        int key = waitKey(10);
        if (key == 'c' || key == 'C')
        {
            if (found)
            {
                allImagePoints.push_back(corners);
                allObjectPoints.push_back(objectPointsPerView);
                capturedCount++;

                cout << "[INFO] Captured view #" << capturedCount << endl;
            }
            else
            {
                cout << "[WARN] Cannot capture: chessboard not detected.\n";
            }
        }
        else if (key == 'q' || key == 'Q' || key == 27) // ESC
        {
            cout << "[INFO] Finish capturing.\n";
            break;
        }
    }

    destroyAllWindows();

    if (allImagePoints.size() < 3)
    {
        cerr << "[ERROR] Not enough valid captures (need >= 3). "
             << "You captured: " << allImagePoints.size() << endl;
        return -1;
    }

    cout << "Total valid views captured: " << allImagePoints.size() << endl;

    // ---------------- Run calibration (Zhang method) ----------------
    Mat cameraMatrix = Mat::eye(3, 3, CV_64F);
    Mat distCoeffs = Mat::zeros(8, 1, CV_64F);
    vector<Mat> rvecs, tvecs;

    int flags = 0;
    TermCriteria criteria(TermCriteria::EPS + TermCriteria::MAX_ITER, 100, DBL_EPSILON);

    double rms = calibrateCamera(
        allObjectPoints,
        allImagePoints,
        imageSize,
        cameraMatrix,
        distCoeffs,
        rvecs,
        tvecs,
        flags,
        criteria);

    cout << "RMS reprojection error: " << rms << endl;

    if (!checkRange(cameraMatrix) || !checkRange(distCoeffs))
    {
        cerr << "[ERROR] Calibration results out of range.\n";
        return -1;
    }

    cout << "\n=== Calibration Results (Zhang) ===\n";
    cout << "Image size: " << imageSize << endl;
    cout << "Camera matrix K (cameraMatrix):\n"
         << cameraMatrix << endl;
    cout << "Distortion coefficients (distCoeffs):\n"
         << distCoeffs.t() << endl;

    // ---------------- Compute R_zhang, t_zhang, P_zhang for each view ----------------
    vector<Mat> R_mats; // store R_zhang[i]
    vector<Mat> P_mats; // store P_zhang[i] = K [R|t]

    R_mats.reserve(rvecs.size());
    P_mats.reserve(rvecs.size());

    cout << "\n=== Extrinsics (per captured view) ===\n";
    for (size_t i = 0; i < rvecs.size(); ++i)
    {
        Mat Ri;
        Rodrigues(rvecs[i], Ri); // rvec -> R (3x3)
        Mat ti = tvecs[i];       // t (3x1)

        Mat extrinsic;
        hconcat(Ri, ti, extrinsic); // [R | t] (3x4)

        Mat Pi = cameraMatrix * extrinsic; // P_zhang = K [R|t]

        R_mats.push_back(Ri);
        P_mats.push_back(Pi);

        // Print results
        cout << "\n--- View #" << i << " ---\n";
        cout << "rvec[" << i << "] = " << rvecs[i].t() << endl;
        cout << "tvec[" << i << "] = " << tvecs[i].t() << endl;
        cout << "R_zhang[" << i << "] =\n"
             << Ri << endl;
        cout << "P_zhang[" << i << "] =\n"
             << Pi << endl;
    }

    // ---------------- Save to file ----------------
    string outFile = "calibration.yaml";
    FileStorage fs(outFile, FileStorage::WRITE);
    if (!fs.isOpened())
    {
        cerr << "[ERROR] Could not open file to write: " << outFile << endl;
        return -1;
    }

    fs << "image_width" << imageSize.width;
    fs << "image_height" << imageSize.height;
    fs << "board_width" << cfg.boardSize.width;
    fs << "board_height" << cfg.boardSize.height;
    fs << "square_size" << cfg.squareSize;
    fs << "camera_matrix" << cameraMatrix;
    fs << "distortion_coefficients" << distCoeffs;

    // Save rvecs and tvecs for each view
    fs << "rvecs" << rvecs;
    fs << "tvecs" << tvecs;

    // Save R_zhang[i] and P_zhang[i] for each view
    fs << "R_mats" << "[";
    for (size_t i = 0; i < R_mats.size(); ++i)
        fs << R_mats[i];
    fs << "]";

    fs << "P_mats" << "[";
    for (size_t i = 0; i < P_mats.size(); ++i)
        fs << P_mats[i];
    fs << "]";

    fs.release();

    cout << "\nCalibration parameters saved to: " << outFile << endl;
    cout << "Done.\n";

    return 0;
}
