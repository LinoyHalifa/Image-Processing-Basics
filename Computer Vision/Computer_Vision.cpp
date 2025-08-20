// Includes
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
using namespace cv;
using namespace std;

// 1. Gaussian Blur
void applyGaussianBlur(const string& imagePath) {
    Mat img = imread(imagePath, IMREAD_GRAYSCALE);
    if (img.empty()) return;
    Mat blurred;
    GaussianBlur(img, blurred, Size(7, 7), 1.5);
    imwrite("blurred.png", blurred);
}

// 2. Canny Edge Detection
void detectEdges(const string& imagePath) {
    Mat img = imread(imagePath, IMREAD_GRAYSCALE);
    if (img.empty()) return;
    Mat edges;
    Canny(img, edges, 50, 150);
    imwrite("edges.png", edges);
    cout << "Edges detected: " << countNonZero(edges) << endl;
}

// 3. Count Connected Components (Blobs)
int countBlobs(const string& imagePath) {
    Mat img = imread(imagePath, IMREAD_GRAYSCALE);
    if (img.empty()) return 0;
    threshold(img, img, 128, 255, THRESH_BINARY);
    Mat labels;
    int nLabels = connectedComponents(img, labels);
    return nLabels - 1; // Exclude background
}

// 4. Pixel Difference between Two Images
void pixelDifference(const string& imgPath1, const string& imgPath2) {
    Mat img1 = imread(imgPath1, IMREAD_GRAYSCALE);
    Mat img2 = imread(imgPath2, IMREAD_GRAYSCALE);
    if (img1.empty() || img2.empty() || img1.size() != img2.size()) return;
    Mat diff;
    absdiff(img1, img2, diff);
    imwrite("diff.png", diff);
    cout << "Changed pixels: " << countNonZero(diff) << endl;
}

// 5. Class-based Image Processor
class ImageProcessor {
private:
    Mat img;
public:
    ImageProcessor(const string& path) {
        img = imread(path, IMREAD_GRAYSCALE);
    }
    void blur() {
        GaussianBlur(img, img, Size(5, 5), 1);
    }
    void detectEdges() {
        Canny(img, img, 100, 200);
    }
    void thresholding() {
        threshold(img, img, 128, 255, THRESH_BINARY);
    }
    void save(const string& outputPath) {
        imwrite(outputPath, img);
    }
};

// 6. Motion Detection using Background Subtraction
void motionDetection(const string& videoPath) {
    VideoCapture cap(videoPath);
    if (!cap.isOpened()) return;
    Mat prevFrame, frame, gray, diff;
    cap >> prevFrame;
    cvtColor(prevFrame, prevFrame, COLOR_BGR2GRAY);
    while (true) {
        cap >> frame;
        if (frame.empty()) break;
        cvtColor(frame, gray, COLOR_BGR2GRAY);
        absdiff(prevFrame, gray, diff);
        threshold(diff, diff, 30, 255, THRESH_BINARY);
        imshow("Motion", diff);
        if (waitKey(30) >= 0) break;
        gray.copyTo(prevFrame);
    }
    cap.release();
    destroyAllWindows();
}

// 7. Calculate and Display Histogram
void calculateHistogram(const string& imagePath) {
    Mat img = imread(imagePath, IMREAD_GRAYSCALE);
    if (img.empty()) return;
    
    // Calculate histogram
    int histSize = 256;
    float range[] = {0, 256};
    const float* histRange = {range};
    Mat hist;
    calcHist(&img, 1, 0, Mat(), hist, 1, &histSize, &histRange);

    // Normalize the histogram to fit in image display
    int hist_w = 512, hist_h = 400;
    int bin_w = cvRound((double) hist_w / histSize);
    Mat histImage(hist_h, hist_w, CV_8UC1, Scalar(255));
    normalize(hist, hist, 0, histImage.rows, NORM_MINMAX);

    // Draw histogram lines
    for (int i = 1; i < histSize; i++) {
        line(histImage,
             Point(bin_w*(i-1), hist_h - cvRound(hist.at<float>(i-1))),
             Point(bin_w*(i), hist_h - cvRound(hist.at<float>(i))),
             Scalar(0), 2);
    }
    imwrite("histogram.png", histImage);
}

// Example usage (to be placed in main if needed)

int main() {
    applyGaussianBlur("Input.png");
    detectEdges("input.png");
    int blobs = countBlobs("input.png");
    cout << "Blobs: " << blobs << endl;
    pixelDifference("img1.png", "img2.png");
    ImageProcessor proc("input.png");
    proc.blur();
    proc.detectEdges();
    proc.save("input.png");
    motionDetection("video.mp4");
    calculateHistogram("input.png");
    return 0;
}

