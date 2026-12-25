#include "common.h"
#include "metrics.h"
#include "segmentation.h"
#include "texture_features.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

const int K = 5;
const int SMOOTH_WINDOW = 5;
const int DEFAULT_SP = 10;
const int DEFAULT_SR = 40;
const float COLOR_WEIGHT = 1.5f;
const float TEXTURE_WEIGHT = 0.7f;

struct Result
{
    std::string name;
    Metrics metrics;
    double silhouette = 0.0;
    double timeMs = 0.0;
};

static cv::Mat concatRows(const std::vector<cv::Mat> &parts)
{
    cv::Mat out;
    cv::vconcat(parts, out);
    return out;
}

static cv::Mat collectFeatures(const std::vector<Sample> &samples,
                               const FeatureExtractor &extractor,
                               int step, bool useMeanShift,
                               int spatialRadius, int colorRadius)
{
    std::vector<cv::Mat> parts;

    for (int i = 0; i < (int)samples.size(); i++)
    {
        cv::Mat image = readImage(samples[i].imagePath);
        if (useMeanShift)
        {
            image = meanShiftFilter(image, spatialRadius, colorRadius);
        }
        cv::Mat features = extractor.extract(image);
        parts.push_back(samplePixels(features, IMG_SIZE, IMG_SIZE, step));
    }
    return concatRows(parts);
}

static void saveOriginalAndGroundTruth(const std::vector<Sample> &test,
                                       const fs::path &outDir)
{
    fs::create_directories(outDir / "predictions" / "original");
    fs::create_directories(outDir / "predictions" / "ground_truth");

    for (int i = 0; i < (int)test.size(); i++)
    {
        cv::imwrite((outDir / "predictions" / "original" / (test[i].name + ".png")).string(),
                    readImage(test[i].imagePath));
        cv::imwrite((outDir / "predictions" / "ground_truth" / (test[i].name + ".png")).string(),
                    colorizeClasses(readMask(test[i].maskPath)));
    }
}

static void writeConfusionCsv(const cv::Mat &confusion, const fs::path &path)
{
    std::ofstream csv(path);
    csv << "cluster";
    for (int c = 0; c < NUM_CLASSES; ++c)
        csv << "," << CLASS_NAMES[c];
    csv << "\n";

    for (int cluster = 0; cluster < confusion.rows; ++cluster)
    {
        csv << cluster;
        for (int c = 0; c < NUM_CLASSES; ++c)
        {
            csv << "," << confusion.at<double>(cluster, c);
        }
        csv << "\n";
    }
}

static void runKSelection(const std::vector<Sample> &train,
                          const std::vector<Sample> &validation,
                          const FeatureExtractor &extractor,
                          const std::vector<float> &weights,
                          const fs::path &csvPath)
{
    std::cout << "\n[ 1 / 4 ] подбор K по силуэту и miou на валидации\n";
    cv::Mat trainFeatures = collectFeatures(train, extractor, 3, false, 0, 0);
    std::vector<cv::Mat> valFeatures, valGt;
    for (int i = 0; i < (int)validation.size(); ++i)
    {
        valFeatures.push_back(extractor.extract(readImage(validation[i].imagePath)));
        valGt.push_back(readMask(validation[i].maskPath));
    }
    cv::Mat valAll = concatRows(valFeatures);

    std::ofstream csv(csvPath);
    csv << "k,silhouette,val_pixel_accuracy,val_mean_iou\n";

    for (int k = 3; k <= 8; ++k)
    {
        KMeansModel model;
        model.fit(trainFeatures, k, 1, 50, weights);

        cv::Mat confusion = cv::Mat::zeros(k, NUM_CLASSES, CV_64F);
        for (int i = 0; i < (int)validation.size(); ++i)
        {
            cv::Mat prediction = model.predictMap(valFeatures[i], IMG_SIZE, IMG_SIZE);
            prediction = majorityFilter(prediction, k, SMOOTH_WINDOW);
            confusion += confusionMatrix(valGt[i], prediction, k);
        }

        std::vector<int> mapping = matchClusters(confusion, NUM_CLASSES);
        Metrics metrics = calcMetrics(confusion, mapping, NUM_CLASSES);

        cv::Mat labels = model.predict(valAll);
        double silhouette = silhouetteScore(model.normalized(valAll), labels, k, 2500);

        csv << k << "," << silhouette << ","
            << metrics.pixelAccuracy << "," << metrics.meanIoU << "\n";
        std::cout << "  K=" << k << ": silhouette=" << silhouette
                  << ", val mIoU=" << metrics.meanIoU << "\n";
    }
}

static std::pair<int, int> tuneMeanShift(const std::vector<Sample> &train,
                                         const std::vector<Sample> &validation,
                                         const FeatureExtractor &extractor,
                                         const std::vector<float> &weights,
                                         const fs::path &csvPath)
{
    std::cout << "\n[ 2 / 4 ] подбор параметров sp и sr meanshift на валидации\n";
    std::vector<cv::Mat> valImages, valGt;
    for (int i = 0; i < (int)validation.size(); ++i)
    {
        valImages.push_back(readImage(validation[i].imagePath));
        valGt.push_back(readMask(validation[i].maskPath));
    }
    std::ofstream csv(csvPath);
    csv << "sp,sr,silhouette,val_pixel_accuracy,val_mean_iou\n";
    int bestSp = DEFAULT_SP;
    int bestSr = DEFAULT_SR;
    double bestIoU = -1.0;

    const int spValues[3] = {6, 10, 14};
    const int srValues[3] = {20, 30, 40};

    for (int a = 0; a < 3; ++a)
    {
        int sp = spValues[a];
        for (int b = 0; b < 3; ++b)
        {
            int sr = srValues[b];
            cv::Mat trainFeatures =
                collectFeatures(train, extractor, 3, true, sp, sr);

            KMeansModel model;
            model.fit(trainFeatures, K, 1, 50, weights);
            cv::Mat confusion = cv::Mat::zeros(K, NUM_CLASSES, CV_64F);
            std::vector<cv::Mat> silParts;

            for (int i = 0; i < (int)validation.size(); ++i)
            {
                cv::Mat smoothed = meanShiftFilter(valImages[i], sp, sr);
                cv::Mat features = extractor.extract(smoothed);
                cv::Mat prediction = model.predictMap(features, IMG_SIZE, IMG_SIZE);
                prediction = majorityFilter(prediction, K, SMOOTH_WINDOW);
                confusion += confusionMatrix(valGt[i], prediction, K);
                silParts.push_back(samplePixels(features, IMG_SIZE, IMG_SIZE, 4));
            }

            std::vector<int> mapping = matchClusters(confusion, NUM_CLASSES);
            Metrics metrics = calcMetrics(confusion, mapping, NUM_CLASSES);
            cv::Mat silFeatures = concatRows(silParts);
            cv::Mat silLabels = model.predict(silFeatures);
            double silhouette =
                silhouetteScore(model.normalized(silFeatures), silLabels, K, 2500);

            csv << sp << "," << sr << "," << silhouette << ","
                << metrics.pixelAccuracy << "," << metrics.meanIoU << "\n";
            std::cout << "  sp=" << sp << ", sr=" << sr
                      << ": val miou =" << metrics.meanIoU
                      << ", silhouette=" << silhouette << "\n";

            if (metrics.meanIoU > bestIoU)
            {
                bestIoU = metrics.meanIoU;
                bestSp = sp;
                bestSr = sr;
            }
        }
    }
    return {bestSp, bestSr};
}
static Result evaluate(const std::string &name,
                       const std::vector<Sample> &train,
                       const std::vector<Sample> &test,
                       const FeatureExtractor &extractor,
                       const std::vector<float> &weights,
                       bool useMeanShift, int spatialRadius, int colorRadius,
                       const fs::path &outDir, std::ofstream &perImage)
{
    std::cout << "\nМетод: " << name << "\n";
    cv::Mat trainFeatures =
        collectFeatures(train, extractor, 2, useMeanShift, spatialRadius, colorRadius);

    KMeansModel model;
    model.fit(trainFeatures, K, 3, 100, weights);

    cv::Mat confusion = cv::Mat::zeros(K, NUM_CLASSES, CV_64F);
    std::vector<cv::Mat> predictions;
    std::vector<cv::Mat> imageConfusions;
    std::vector<cv::Mat> silhouetteParts;
    double totalTimeMs = 0.0;

    for (int i = 0; i < (int)test.size(); i++)
    {
        double start = (double)cv::getTickCount();
        cv::Mat image = readImage(test[i].imagePath);
        if (useMeanShift)
        {
            image = meanShiftFilter(image, spatialRadius, colorRadius);
        }
        cv::Mat features = extractor.extract(image);
        cv::Mat prediction = model.predictMap(features, IMG_SIZE, IMG_SIZE);
        prediction = majorityFilter(prediction, K, SMOOTH_WINDOW);
        double finish = (double)cv::getTickCount();
        totalTimeMs += (finish - start) / cv::getTickFrequency() * 1000.0;
        cv::Mat gt = readMask(test[i].maskPath);
        cv::Mat imageConfusion = confusionMatrix(gt, prediction, K);
        confusion += imageConfusion;
        predictions.push_back(prediction);
        imageConfusions.push_back(imageConfusion);
        silhouetteParts.push_back(samplePixels(features, IMG_SIZE, IMG_SIZE, 4));
    }
    std::vector<int> mapping = matchClusters(confusion, NUM_CLASSES);
    Result result;
    result.name = name;
    result.metrics = calcMetrics(confusion, mapping, NUM_CLASSES);
    result.timeMs = test.empty() ? 0.0 : totalTimeMs / test.size();

    cv::Mat silFeatures = concatRows(silhouetteParts);
    cv::Mat silLabels = model.predict(silFeatures);
    result.silhouette = silhouetteScore(model.normalized(silFeatures), silLabels, K, 3000);
    for (int i = 0; i < (int)test.size(); ++i)
    {
        Metrics m = calcMetrics(imageConfusions[i], mapping, NUM_CLASSES);
        perImage << name << "," << test[i].name << ","
                 << m.pixelAccuracy << "," << m.meanIoU << ","
                 << m.macroF1 << "," << m.kappa << "\n";
    }

    fs::path predDir = outDir / "predictions" / name;
    fs::create_directories(predDir);
    for (int i = 0; i < (int)test.size(); ++i)
    {
        cv::Mat colored = colorizeClusters(predictions[i], mapping);
        cv::imwrite((predDir / (test[i].name + ".png")).string(), colored);
    }
    writeConfusionCsv(confusion, outDir / "metrics" / ("confusion_" + name + ".csv"));
    return result;
}

static void saveFeatureMaps(const Sample &sample,
                            const FeatureExtractor &extractor,
                            const fs::path &outDir)
{
    fs::create_directories(outDir / "features");

    cv::Mat image = readImage(sample.imagePath);
    cv::Mat features = extractor.extract(image);

    cv::Mat map = features.reshape(extractor.dims(), IMG_SIZE);
    std::vector<cv::Mat> channels;
    cv::split(map, channels);

    for (int c = 0; c < (int)channels.size(); ++c)
    {
        cv::Mat normalized;
        cv::normalize(channels[c], normalized, 0, 255, cv::NORM_MINMAX);

        cv::Mat image8u;
        normalized.convertTo(image8u, CV_8U);
        cv::imwrite((outDir / "features" / (extractor.names()[c] + ".png")).string(),
                    image8u);
    }
    cv::imwrite((outDir / "features" / "original.png").string(), image);
}

static void printSummary(const std::vector<Result> &results)
{
    std::cout << "\n=== Итоги на тестовой выборке ===\n";
    std::cout << "Метод\tPA\tmIoU\tF1\tkappa\tsilhouette\tms/image\n";

    for (int i = 0; i < (int)results.size(); i++)
    {
        const Result &r = results[i];
        std::cout << r.name << "\t"
                  << r.metrics.pixelAccuracy << "\t"
                  << r.metrics.meanIoU << "\t"
                  << r.metrics.macroF1 << "\t"
                  << r.metrics.kappa << "\t"
                  << r.silhouette << "\t"
                  << r.timeMs << "\n";
    }
}

int main(int argc, char **argv)
{
    std::string dataDir = "data/raw";
    std::string outDir = "results";
    bool tune = false;
    std::vector<std::string> positional;
    try
    {
        for (int i = 1; i < argc; ++i)
        {
            std::string arg = argv[i];
            if (arg == "--tune")
            {
                tune = true;
            }
            else if (!arg.empty() && arg[0] == '-')
            {
                std::cerr << "неизвестный параметр: " << arg << "\n";
                return 1;
            }
            else
            {
                positional.push_back(arg);
            }
        }
        if (positional.size() > 0)
            dataDir = positional[0];
        if (positional.size() > 1)
            outDir = positional[1];

        cv::setRNGSeed(67);
        fs::path out = outDir;
        fs::create_directories(out / "metrics");
        fs::create_directories(out / "predictions");

        std::cout << "Загрузка датасета : " << dataDir << "\n";
        std::vector<Sample> samples = loadSamples(dataDir);

        std::vector<Sample> train, validation, test;
        for (int i = 0; i < (int)samples.size(); i++)
        {
            const Sample &s = samples[i];
            if (s.tile <= 5)
            {
                train.push_back(s);
            }
            else if (s.tile == 6)
            {
                validation.push_back(s);
            }
            else
            {
                test.push_back(s);
            }
        }
        std::cout << "изображений: " << samples.size()
                  << " ( train=" << train.size()
                  << ", validation=" << validation.size()
                  << ", test =" << test.size() << " )\n";

        if (train.empty() || validation.empty() || test.empty())
        {
            throw std::runtime_error("Одна из частей выборки пустая");
        }

        saveOriginalAndGroundTruth(test, out);
        FeatureExtractor colorExtractor(false);
        FeatureExtractor textureExtractor(true);

        std::vector<float> colorWeights(3, 1.0f);
        std::vector<float> textureWeights(15, TEXTURE_WEIGHT);
        for (int i = 0; i < 6; ++i)
            textureWeights[i] = COLOR_WEIGHT;

        runKSelection(train, validation, textureExtractor, textureWeights,
                      out / "metrics" / "k_selection.csv");

        int sp = DEFAULT_SP;
        int sr = DEFAULT_SR;
        if (tune)
        {
            std::pair<int, int> best = tuneMeanShift(
                train, validation, colorExtractor, colorWeights,
                out / "metrics" / "meanshift_tuning.csv");
            sp = best.first;
            sr = best.second;
            std::cout << "лучшие параметры Mean Shift: sp=" << sp
                      << ", sr=" << sr << "\n";
        }
        std::cout << "\n[ 3 / 4 ] обучение и оценка методов\n";

        std::ofstream perImage(out / "metrics" / "per_image.csv");
        perImage << "method,image,pixel_accuracy,mean_iou,macro_f1,kappa\n";
        std::vector<Result> results;
        results.push_back(evaluate("kmeans_color", train, test,
                                   colorExtractor, colorWeights,
                                   false, 0, 0, out, perImage));
        results.push_back(evaluate("kmeans_texture", train, test,
                                   textureExtractor, textureWeights,
                                   false, 0, 0, out, perImage));
        results.push_back(evaluate("meanshift_color", train, test,
                                   colorExtractor, colorWeights,
                                   true, sp, sr, out, perImage));
        results.push_back(evaluate("meanshift_texture", train, test,
                                   textureExtractor, textureWeights,
                                   true, sp, sr, out, perImage));
        perImage.close();
        std::ofstream summary(out / "metrics" / "summary.csv");
        summary << "method,pixel_accuracy,mean_iou,macro_f1,kappa,silhouette,time_ms\n";
        for (int i = 0; i < (int)results.size(); ++i)
        {
            const Result &r = results[i];
            summary << r.name << ","
                    << r.metrics.pixelAccuracy << ","
                    << r.metrics.meanIoU << ","
                    << r.metrics.macroF1 << ","
                    << r.metrics.kappa << ","
                    << r.silhouette << ","
                    << r.timeMs << "\n";
        }

        saveFeatureMaps(test.front(), textureExtractor, out);
        printSummary(results);

        std::cout << "\n[ 4 / 4 ] Результаты сохранены в " << outDir << "\n";
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "Ошибка: " << error.what() << '\n';
        return 1;
    }
}