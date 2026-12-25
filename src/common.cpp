#include "common.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace fs = std::filesystem;

const char *CLASS_NAMES[NUM_CLASSES] = {
    "building", "land", "road", "vegetation", "water"};

static const cv::Vec3b CLASS_COLORS[NUM_CLASSES] = {
    cv::Vec3b(152, 16, 60),   // строения
    cv::Vec3b(246, 41, 132),  // земля
    cv::Vec3b(228, 193, 110), // дорога
    cv::Vec3b(58, 221, 254),  // растительность
    cv::Vec3b(41, 169, 226)   // вода
};

static const cv::Vec3b IGNORE_COLOR(200, 200, 200);

cv::Vec3b classColor(int id)
{
    if (id < 0 || id >= NUM_CLASSES)
        return IGNORE_COLOR;
    return CLASS_COLORS[id];
}

static int decodeMaskPixel(const cv::Vec3b &p)
{
    for (int c = 0; c < NUM_CLASSES; c++)
    {
        int d0 = std::abs(int(p[0]) - int(CLASS_COLORS[c][0]));
        int d1 = std::abs(int(p[1]) - int(CLASS_COLORS[c][1]));
        int d2 = std::abs(int(p[2]) - int(CLASS_COLORS[c][2]));
        int diff = std::max(d0, std::max(d1, d2));
        if (diff <= 2)
            return c;
    }
    return IGNORE_LABEL;
}

std::vector<Sample> loadSamples(const std::filesystem::path &datasetRoot)
{
    fs::path root = datasetRoot;
    fs::path nested = root / "Semantic segmentation dataset";
    if (fs::exists(nested) && fs::is_directory(nested))
    {
        root = nested;
    }
    std::vector<Sample> samples;
    for (int tile = 1; tile <= 8; tile++)
    {
        fs::path tileDir = root / ("Tile " + std::to_string(tile));
        fs::path imagesDir = tileDir / "images";
        fs::path masksDir = tileDir / "masks";
        if (!fs::exists(imagesDir) || !fs::exists(masksDir))
            continue;

        std::vector<fs::path> images;
        for (const auto &entry : fs::directory_iterator(imagesDir))
        {
            if (!entry.is_regular_file())
                continue;
            std::string ext = entry.path().extension().string();
            if (ext == ".jpg" || ext == ".jpeg" || ext == ".png")
            {
                images.push_back(entry.path());
            }
        }
        std::sort(images.begin(), images.end());

        for (const fs::path &imagePath : images)
        {
            fs::path maskPath = masksDir / imagePath.filename();
            maskPath.replace_extension(".png");
            if (!fs::exists(maskPath))
            {
                throw std::runtime_error("Не найдена маска: " + maskPath.string());
            }

            Sample s;
            s.imagePath = imagePath;
            s.maskPath = maskPath;
            s.tile = tile;
            s.name = "tile" + std::to_string(tile) + "_" + imagePath.stem().string();
            samples.push_back(s);
        }
    }

    if (samples.empty())
    {
        throw std::runtime_error("не найдены папки Tile 1 ... Tile 8 : " + root.string());
    }
    return samples;
}

cv::Mat readImage(const std::filesystem::path &path)
{
    cv::Mat image = cv::imread(path.string(), cv::IMREAD_COLOR);
    if (image.empty())
    {
        throw std::runtime_error("не удалось открыть изображение: " + path.string());
    }
    if (image.cols != IMG_SIZE || image.rows != IMG_SIZE)
    {
        cv::resize(image, image, cv::Size(IMG_SIZE, IMG_SIZE), 0, 0, cv::INTER_AREA);
    }
    return image;
}

cv::Mat readMask(const std::filesystem::path &path)
{
    cv::Mat mask = cv::imread(path.string(), cv::IMREAD_COLOR);
    if (mask.empty())
    {
        throw std::runtime_error("Не удалось открыть маску: " + path.string());
    }
    if (mask.cols != IMG_SIZE || mask.rows != IMG_SIZE)
    {
        cv::resize(mask, mask, cv::Size(IMG_SIZE, IMG_SIZE), 0, 0, cv::INTER_NEAREST);
    }

    cv::Mat labels(mask.rows, mask.cols, CV_8U, cv::Scalar(IGNORE_LABEL));
    for (int y = 0; y < mask.rows; y++)
    {
        const cv::Vec3b *src = mask.ptr<cv::Vec3b>(y);
        uchar *dst = labels.ptr<uchar>(y);
        for (int x = 0; x < mask.cols; x++)
        {
            dst[x] = (uchar)decodeMaskPixel(src[x]);
        }
    }
    return labels;
}

cv::Mat colorizeClasses(const cv::Mat &classMap)
{
    cv::Mat out(classMap.rows, classMap.cols, CV_8UC3, IGNORE_COLOR);
    for (int y = 0; y < classMap.rows; y++)
    {
        const uchar *src = classMap.ptr<uchar>(y);
        cv::Vec3b *dst = out.ptr<cv::Vec3b>(y);
        for (int x = 0; x < classMap.cols; x++)
        {
            dst[x] = classColor(src[x]);
        }
    }
    return out;
}

cv::Mat colorizeClusters(const cv::Mat &clusterMap, const std::vector<int> &clusterToClass)
{
    cv::Mat out(clusterMap.rows, clusterMap.cols, CV_8UC3, IGNORE_COLOR);
    for (int y = 0; y < clusterMap.rows; y++)
    {
        const int *src = clusterMap.ptr<int>(y);
        cv::Vec3b *dst = out.ptr<cv::Vec3b>(y);
        for (int x = 0; x < clusterMap.cols; x++)
        {
            int cluster = src[x];
            int id = -1;
            if (cluster >= 0 && cluster < (int)clusterToClass.size())
            {
                id = clusterToClass[cluster];
            }
            dst[x] = classColor(id);
        }
    }
    return out;
}
