/**
 * Python interface for SuperGlue: https://github.com/magicleap/SuperGluePretrainedNetwork
 */

#include "PyDetector.h"
#include <rtabmap/utilite/ULogger.h>
#include <rtabmap/utilite/UDirectory.h>
#include <rtabmap/utilite/UFile.h>
#include <rtabmap/utilite/UStl.h>
#include <rtabmap/utilite/UConversion.h>
#include <rtabmap/utilite/UTimer.h>

#include <pybind11/embed.h>

#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#include <numpy/arrayobject.h>

namespace rtabmap
{

// PyDetector::PyDetector(const ParametersMap & parameters) :
// 		pModule_(0),
// 		pFunc_(0),
// 		path_(Parameters::defaultPyDetectorPath()),
// 		cuda_(Parameters::defaultPyDetectorCuda())
// {
// 	this->parseParameters(parameters);

// 	UDEBUG("path = %s", path_.c_str());
// 	if(!UFile::exists(path_) || UFile::getExtension(path_).compare("py") != 0)
// 	{
// 		UERROR("Cannot initialize Python detector, the path is not valid: \"%s\"=\"%s\"",
// 				Parameters::kPyDetectorPath().c_str(), path_.c_str());
// 		return;
// 	}

// 	pybind11::gil_scoped_acquire acquire;
	
// 	std::string matcherPythonDir = UDirectory::getDir(path_);
// 	if(!matcherPythonDir.empty())
// 	{
// 		PyRun_SimpleString("import sys");
// 		PyRun_SimpleString(uFormat("sys.path.append(\"%s\")", matcherPythonDir.c_str()).c_str());
// 	}

// 	_import_array();

// 	std::string scriptName = uSplit(UFile::getName(path_), '.').front();
// 	PyObject * pName = PyUnicode_FromString(scriptName.c_str());
// 	UDEBUG("PyImport_Import() beg");
// 	pModule_ = PyImport_Import(pName);
// 	UDEBUG("PyImport_Import() end");

// 	Py_DECREF(pName);

// 	if(!pModule_)
// 	{
// 		UERROR("Module \"%s\" could not be imported! (File=\"%s\")", scriptName.c_str(), path_.c_str());
// 		UERROR("%s", getPythonTraceback().c_str());
// 	}
// }

// PyDetector::~PyDetector()
// {
// 	pybind11::gil_scoped_acquire acquire;

// 	if(pFunc_)
// 	{
// 		Py_DECREF(pFunc_);
// 	}
// 	if(pModule_)
// 	{
// 		Py_DECREF(pModule_);
// 	}
// }

// void PyDetector::parseParameters(const ParametersMap & parameters)
// {
// 	Feature2D::parseParameters(parameters);

// 	Parameters::parse(parameters, Parameters::kPyDetectorPath(), path_);
// 	Parameters::parse(parameters, Parameters::kPyDetectorCuda(), cuda_);

// 	path_ = uReplaceChar(path_, '~', UDirectory::homeDir());
// }

// std::vector<cv::KeyPoint> PyDetector::generateKeypointsImpl(const cv::Mat & image, const cv::Rect & roi, const cv::Mat & mask)
// {
// 	UDEBUG("");
// 	descriptors_ = cv::Mat();
// 	UASSERT(!image.empty() && image.channels() == 1 && image.depth() == CV_8U);
// 	std::vector<cv::KeyPoint> keypoints;
// 	cv::Mat imgRoi(image, roi);

// 	UTimer timer;

// 	if(!pModule_)
// 	{
// 		UERROR("Python detector module not loaded!");
// 		return keypoints;
// 	}

// 	pybind11::gil_scoped_acquire acquire;

// 	if(!pFunc_)
// 	{
// 		PyObject * pFunc = PyObject_GetAttrString(pModule_, "init");
// 		if(pFunc)
// 		{
// 			if(PyCallable_Check(pFunc))
// 			{
// 				PyObject * result = PyObject_CallFunction(pFunc, "i", cuda_?1:0);

// 				if(result == NULL)
// 				{
// 					UERROR("Call to \"init(...)\" in \"%s\" failed!", path_.c_str());
// 					UERROR("%s", getPythonTraceback().c_str());
// 					return keypoints;
// 				}
// 				Py_DECREF(result);

// 				pFunc_ = PyObject_GetAttrString(pModule_, "detect");
// 				if(pFunc_ && PyCallable_Check(pFunc_))
// 				{
// 					// we are ready!
// 				}
// 				else
// 				{
// 					UERROR("Cannot find method \"detect(...)\" in %s", path_.c_str());
// 					UERROR("%s", getPythonTraceback().c_str());
// 					if(pFunc_)
// 					{
// 						Py_DECREF(pFunc_);
// 						pFunc_ = 0;
// 					}
// 					return keypoints;
// 				}
// 			}
// 			else
// 			{
// 				UERROR("Cannot call method \"init(...)\" in %s", path_.c_str());
// 				UERROR("%s", getPythonTraceback().c_str());
// 				return keypoints;
// 			}
// 			Py_DECREF(pFunc);
// 		}
// 		else
// 		{
// 			UERROR("Cannot find method \"init(...)\"");
// 			UERROR("%s", getPythonTraceback().c_str());
// 			return keypoints;
// 		}
// 		UDEBUG("init time = %fs", timer.ticks());
// 	}

// 	if(pFunc_)
// 	{
// 		npy_intp dims[2] = {imgRoi.rows, imgRoi.cols};
// 		PyObject* pImageBuffer = PyArray_SimpleNewFromData(2, dims, NPY_UBYTE, (void*)imgRoi.data);
// 		UASSERT(pImageBuffer);

// 		UDEBUG("Preparing data time = %fs", timer.ticks());

// 		PyObject *pReturn = PyObject_CallFunctionObjArgs(pFunc_, pImageBuffer, NULL);
// 		if(pReturn == NULL)
// 		{
// 			UERROR("Failed to call match() function!");
// 			UERROR("%s", getPythonTraceback().c_str());
// 		}
// 		else
// 		{
// 			UDEBUG("Python detector time = %fs", timer.ticks());

// 			if (PyTuple_Check(pReturn) && PyTuple_GET_SIZE(pReturn) == 2)
// 			{
// 				PyObject *kptsPtr = PyTuple_GET_ITEM(pReturn, 0);
// 				PyObject *descPtr = PyTuple_GET_ITEM(pReturn, 1);
// 				if(PyArray_Check(kptsPtr) && PyArray_Check(descPtr))
// 				{
// 					PyArrayObject *arrayPtr = reinterpret_cast<PyArrayObject*>(kptsPtr);
// 					int nKpts = PyArray_SHAPE(arrayPtr)[0];
// 					int kptSize = PyArray_SHAPE(arrayPtr)[1];
// 					int type = PyArray_TYPE(arrayPtr);
// 					UDEBUG("Kpts array %dx%d (type=%d)", nKpts, kptSize, type);
// 					UASSERT(kptSize == 3);
// 					UASSERT_MSG(type == NPY_FLOAT, uFormat("Returned matches should type FLOAT=11, received type=%d", type).c_str());

// 					float* c_out = reinterpret_cast<float*>(PyArray_DATA(arrayPtr));
// 					keypoints.reserve(nKpts);
// 					for (int i = 0; i < nKpts*kptSize; i+=kptSize)
// 					{
// 						cv::KeyPoint kpt(c_out[i], c_out[i+1], 8, -1, c_out[i+2]);
// 						keypoints.push_back(kpt);
// 					}

// 					arrayPtr = reinterpret_cast<PyArrayObject*>(descPtr);
// 					int nDesc = PyArray_SHAPE(arrayPtr)[0];
// 					UASSERT(nDesc = nKpts);
// 					int dim = PyArray_SHAPE(arrayPtr)[1];
// 					type = PyArray_TYPE(arrayPtr);
// 					UDEBUG("Desc array %dx%d (type=%d)", nDesc, dim, type);
// 					UASSERT_MSG(type == NPY_FLOAT, uFormat("Returned matches should type FLOAT=11, received type=%d", type).c_str());

// 					c_out = reinterpret_cast<float*>(PyArray_DATA(arrayPtr));
// 					for (int i = 0; i < nDesc*dim; i+=dim)
// 					{
// 						cv::Mat descriptor = cv::Mat(1, dim, CV_32FC1, &c_out[i]).clone();
// 						descriptors_.push_back(descriptor);
// 					}
// 				}
// 			}
// 			else
// 			{
// 				UWARN("Expected tuple (Kpts 3 x N, Descriptors dim x N), returning empty features.");
// 			}
// 			Py_DECREF(pReturn);
// 		}
// 		Py_DECREF(pImageBuffer);
// 	}

// 	return keypoints;
// }

// cv::Mat PyDetector::generateDescriptorsImpl(const cv::Mat & image, std::vector<cv::KeyPoint> & keypoints) const
// {
// 	UASSERT((int)keypoints.size() == descriptors_.rows);
// 	return descriptors_;
// }

//////////////////////////
//XFeat
//////////////////////////
PyDetector::PyDetector(const ParametersMap & parameters)
{
	this->parseParameters(parameters);
	
	// 初始化 XFeat 模型
    bool use_cuda = true;  // 是否使用 CUDA
    std::string weights_path = "/home/nan_cheng/Desktop/rtabmap/xfeat/model_scripted.pt";  // 权重文件路径
    int64_t top_k = 65536;
	xfeat_model_ = std::make_shared<XFeatImpl>(use_cuda, weights_path, top_k);
	keypoints_ = std::vector<cv::KeyPoint>();
	descriptors_ = cv::Mat();
}

PyDetector::~PyDetector()
{
}

void PyDetector::parseParameters(const ParametersMap & parameters)
{
	Feature2D::parseParameters(parameters);
}

torch::Tensor PyDetector::preprocessImage(const cv::Mat& image) {   
    // 转换为浮点型
    cv::Mat float_gray;
    image.convertTo(float_gray, CV_32F);
    
    // 创建 Torch 张量 (形状: [H, W])
    return torch::from_blob(
        float_gray.data, 
        {float_gray.rows, float_gray.cols}, 
        torch::kFloat32
    ).clone();  // 克隆以确保数据独立
}

void PyDetector::convertResultsToOpenCV(const torch::Tensor& kpts_tensor, const torch::Tensor& desc_tensor) {
    // 确保张量在 CPU 上
    auto kpts_cpu = kpts_tensor.to(torch::kCPU).contiguous();
    auto desc_cpu = desc_tensor.to(torch::kCPU).contiguous();
    
    // 检查关键点张量形状 [N, 3]
    if (kpts_cpu.dim() != 2 || kpts_cpu.size(1) != 3) {
        throw std::runtime_error("Invalid keypoints tensor shape");
    }
    
    // 检查描述符张量形状 [N, D]
    if (desc_cpu.dim() != 2) {
        throw std::runtime_error("Invalid descriptors tensor shape");
    }
    
    // 获取关键点数据访问器
    auto kpts_a = kpts_cpu.accessor<float, 2>();
    int num_kpts = kpts_cpu.size(0);

	// 创建 OpenCV 关键点矩阵
    keypoints_.clear();

	// 复制数据到 OpenCV 矩阵
	keypoints_.reserve(num_kpts);
    for (int i = 0; i < num_kpts; i++) {
        // 关键点格式: [x, y, score]
        float x = kpts_a[i][0];
        float y = kpts_a[i][1];
        float score = kpts_a[i][2];
        
        // 创建关键点 (size=8, angle=-1 表示未计算方向)
        keypoints_.emplace_back(x, y, 8, -1, score);
    }
    
    // 获取描述符数据访问器
    auto desc_a = desc_cpu.accessor<float, 2>();
    int desc_dim = desc_cpu.size(1);
    
    // 创建 OpenCV 描述符矩阵
    descriptors_ = cv::Mat(num_kpts, desc_dim, CV_32F);
    
    // 复制数据到 OpenCV 矩阵
    for (int i = 0; i < num_kpts; i++) {
        // 复制描述符
        for (int j = 0; j < desc_dim; j++) {
            descriptors_.at<float>(i, j) = desc_a[i][j];
        }
    }
}

std::vector<cv::KeyPoint> PyDetector::generateKeypointsImpl(const cv::Mat & image, const cv::Rect & roi, const cv::Mat & mask)
{
	UDEBUG("");
	keypoints_.clear();
	descriptors_ = cv::Mat();
	UASSERT(!image.empty() && image.channels() == 1 && image.depth() == CV_8U);
	cv::Mat imgRoi(image, roi);

	UTimer timer;
    
    // 预处理图像
    torch::Tensor input_tensor = preprocessImage(imgRoi);
    
    // 执行特征检测和描述符计算
    auto [kpts_tensor, desc_tensor] = xfeat_model_->detectAndCompute(input_tensor);
    
    // 转换结果到 OpenCV 格式
    convertResultsToOpenCV(kpts_tensor, desc_tensor);

	return keypoints_;
}

cv::Mat PyDetector::generateDescriptorsImpl(const cv::Mat & image, std::vector<cv::KeyPoint> & keypoints) const
{
    std::cout << "keypoints.size():" << keypoints.size() << std::endl;
    std::cout << "descriptors_.rows:" << descriptors_.rows << std::endl;
	UASSERT((int)keypoints.size() == descriptors_.rows);
	return descriptors_;
}

}
