/**
 * Python interface for python local feature detectors like:
 *  - SuperPoint: https://github.com/magicleap/SuperPointPretrainedNetwork
 */

#ifndef PYDETECTOR_H
#define PYDETECTOR_H

#include <rtabmap/core/xfeat.h>
#include <rtabmap/core/Features2d.h>
#include <opencv2/core/types.hpp>
#include <opencv2/core/mat.hpp>
#include <vector>

#include "rtabmap/core/PythonInterface.h"
#include <Python.h>

namespace rtabmap
{

// class PyDetector : public Feature2D
// {
// public:
// 	PyDetector(const ParametersMap & parameters = ParametersMap());
// 	virtual ~PyDetector();

// 	virtual void parseParameters(const ParametersMap & parameters);
// 	virtual Feature2D::Type getType() const {return kFeaturePyDetector;}

// private:
// 	virtual std::vector<cv::KeyPoint> generateKeypointsImpl(const cv::Mat & image, const cv::Rect & roi, const cv::Mat & mask = cv::Mat());
// 	virtual cv::Mat generateDescriptorsImpl(const cv::Mat & image, std::vector<cv::KeyPoint> & keypoints) const;

// private:
//   PyObject * pModule_;
//   PyObject * pFunc_;
//   std::string path_;
//   bool cuda_;
//   cv::Mat descriptors_;
// };

//XFeat
class PyDetector : public Feature2D
{
public:
	PyDetector(const ParametersMap & parameters = ParametersMap());
	virtual ~PyDetector();

	virtual void parseParameters(const ParametersMap & parameters);
	virtual Feature2D::Type getType() const {return kFeatureXFeat;}

private:
	virtual std::vector<cv::KeyPoint> generateKeypointsImpl(const cv::Mat & image, const cv::Rect & roi, const cv::Mat & mask = cv::Mat());
	virtual cv::Mat generateDescriptorsImpl(const cv::Mat & image, std::vector<cv::KeyPoint> & keypoints) const;

private:
    std::vector<cv::KeyPoint> keypoints_;
    cv::Mat descriptors_;
    std::shared_ptr<XFeatImpl> xfeat_model_;  // 使用之前实现的 XFeat C++ 模型

    // 辅助函数
    torch::Tensor preprocessImage(const cv::Mat& image);
    void convertResultsToOpenCV(const torch::Tensor& kpts_tensor, const torch::Tensor& desc_tensor);
};

}

#endif
