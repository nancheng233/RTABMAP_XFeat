#ifdef slots
#undef slots
#endif

#include <torch/torch.h>


// Basic Convolutional Layer
class BasicLayerImpl : public torch::nn::Module {
private:
    torch::nn::Sequential layer{nullptr};

public:
    BasicLayerImpl(int in_channels, int out_channels, 
                   int kernel_size = 3, int stride = 1, 
                   int padding = 1, int dilation = 1, bool bias = false) {
                        layer = torch::nn::Sequential(
                        torch::nn::Conv2d(torch::nn::Conv2dOptions(in_channels, out_channels, kernel_size)
                            .stride(stride).padding(padding).dilation(dilation).bias(bias)),
                            torch::nn::BatchNorm2d(torch::nn::BatchNorm2dOptions(out_channels).affine(false)),
                            torch::nn::ReLU(torch::nn::ReLUOptions().inplace(true))
                        );
                        register_module("layer", layer);
                   }
    torch::Tensor forward(torch::Tensor x) {
        return layer->forward(x);
    }
};
TORCH_MODULE(BasicLayer);


// XFeat Model
class XFeatModelImpl : public torch::nn::Module {
public:
    XFeatModelImpl() {
        // 初始化所有子模块
        norm = register_module("norm", torch::nn::InstanceNorm2d(1));
        
        skip1 = register_module("skip1", torch::nn::Sequential(
            torch::nn::AvgPool2d(torch::nn::AvgPool2dOptions(4).stride(4)),
            torch::nn::Conv2d(torch::nn::Conv2dOptions(1, 24, 1).stride(1))
        ));
        
        block1 = register_module("block1", torch::nn::Sequential(
            BasicLayer(1, 4, 3, 1, 1),
            BasicLayer(4, 8, 3, 2, 1),
            BasicLayer(8, 8, 3, 1, 1),
            BasicLayer(8, 24, 3, 2, 1)
        ));
        
        // 其他 block2-block5 类似，此处省略重复代码（完整代码需补充）
        block2 = register_module("block2", torch::nn::Sequential(
            BasicLayer(24, 24, 3, 1, 1),
            BasicLayer(24, 24, 3, 1, 1)
        ));

        // self.block2 = nn.Sequential(
        // 									BasicLayer(24, 24, stride=1),
        // 									BasicLayer(24, 24, stride=1),
        // 								 )

        block3 = register_module("block3", torch::nn::Sequential(
            BasicLayer(24, 64, 3, 2, 1),
            BasicLayer(64, 64, 3, 1, 1),
            BasicLayer(64, 64, 1, 1, 0)
        ));

        // self.block3 = nn.Sequential(
        // 									BasicLayer(24, 64, stride=2),
        // 									BasicLayer(64, 64, stride=1),
        // 									BasicLayer(64, 64, 1, padding=0),
        // 								 )

        block4 = register_module("block4", torch::nn::Sequential(
            BasicLayer(64, 64, 3, 2, 1),
            BasicLayer(64, 64, 3, 1, 1),
            BasicLayer(64, 64, 3, 1, 1)
        ));

        // self.block4 = nn.Sequential(
        // 									BasicLayer(64, 64, stride=2),
        // 									BasicLayer(64, 64, stride=1),
        // 									BasicLayer(64, 64, stride=1),
        // 								 )

        block5 = register_module("block5", torch::nn::Sequential(
            BasicLayer(64, 128, 3, 2, 1),
            BasicLayer(128, 128, 3, 1, 1),
            BasicLayer(128, 128, 3, 1, 1),
            BasicLayer(128, 64, 1, 1, 0)
        ));

        // self.block5 = nn.Sequential(
        // 									BasicLayer( 64, 128, stride=2),
        // 									BasicLayer(128, 128, stride=1),
        // 									BasicLayer(128, 128, stride=1),
        // 									BasicLayer(128,  64, 1, padding=0),
        // 								 )

        // 金字塔融合模块
        block_fusion = register_module("block_fusion", torch::nn::Sequential(
            BasicLayer(64, 64, 3, 1 ,1),
            BasicLayer(64, 64, 3, 1 ,1),
            torch::nn::Conv2d(torch::nn::Conv2dOptions(64, 64, 1))
        ));

        // self.block_fusion = nn.Sequential(
        //                             BasicLayer(64, 64, stride=1),
        //                             BasicLayer(64, 64, stride=1),
        //                             nn.Conv2d (64, 64, 1, padding=0)
        //                             )

        // 热图头
        heatmap_head = register_module("heatmap_head", torch::nn::Sequential(
            BasicLayer(64, 64, 1, 1, 0),
            BasicLayer(64, 64, 1, 1, 0),
            torch::nn::Conv2d(torch::nn::Conv2dOptions(64, 1, 1)),
            torch::nn::Sigmoid()
        ));

        // self.heatmap_head = nn.Sequential(
        //                                 BasicLayer(64, 64, 1, padding=0),
        //                                 BasicLayer(64, 64, 1, padding=0),
        //                                 nn.Conv2d (64, 1, 1),
        //                                 nn.Sigmoid()
        //                             )

        // 关键点头
        keypoint_head = register_module("keypoint_head", torch::nn::Sequential(
            BasicLayer(64, 64, 1, 1, 0),
            BasicLayer(64, 64, 1, 1, 0),
            BasicLayer(64, 64, 1, 1, 0),
            torch::nn::Conv2d(torch::nn::Conv2dOptions(64, 65, 1))
        ));

        // self.keypoint_head = nn.Sequential(
        //                                 BasicLayer(64, 64, 1, padding=0),
        //                                 BasicLayer(64, 64, 1, padding=0),
        //                                 BasicLayer(64, 64, 1, padding=0),
        //                                 nn.Conv2d (64, 65, 1),
        //                             )

        // Fine Matcher MLP
        fine_matcher = register_module("fine_matcher", torch::nn::Sequential(
            torch::nn::Linear(128, 512),
            torch::nn::BatchNorm1d(torch::nn::BatchNorm1dOptions(512).affine(false)),
            torch::nn::ReLU(torch::nn::ReLUOptions().inplace(true)),
            torch::nn::Linear(512, 512),
            torch::nn::BatchNorm1d(torch::nn::BatchNorm1dOptions(512).affine(false)),
            torch::nn::ReLU(torch::nn::ReLUOptions().inplace(true)),
            torch::nn::Linear(512, 512),
            torch::nn::BatchNorm1d(torch::nn::BatchNorm1dOptions(512).affine(false)),
            torch::nn::ReLU(torch::nn::ReLUOptions().inplace(true)),
            torch::nn::Linear(512, 512),
            torch::nn::BatchNorm1d(torch::nn::BatchNorm1dOptions(512).affine(false)),
            torch::nn::ReLU(torch::nn::ReLUOptions().inplace(true)),
            torch::nn::Linear(512, 64)
        ));
    }


    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> forward(torch::Tensor x) {
        // 仅对预处理部分禁用梯度
        {
            torch::NoGradGuard no_grad;
            x = x.mean(1, true);   // keepdim=true
            x = norm(x);
        }  // no_grad 在此处析构，后续操作恢复梯度计算
        
        // 主干网络
        auto x1 = block1->forward(x);
        auto x_skip = skip1->forward(x);
        auto x2 = block2->forward(x1 + x_skip);
        auto x3 = block3->forward(x2);
        auto x4 = block4->forward(x3);
        auto x5 = block5->forward(x4);
        
        // 金字塔融合
        x4 = torch::nn::functional::interpolate(x4, 
            torch::nn::functional::InterpolateFuncOptions()
                .size(std::vector<int64_t>{x3.size(2), x3.size(3)})
                .mode(torch::kBilinear)
                .align_corners(false)
        );
        x5 = torch::nn::functional::interpolate(x5, 
            torch::nn::functional::InterpolateFuncOptions()
                .size(std::vector<int64_t>{x3.size(2), x3.size(3)})
                .mode(torch::kBilinear)
                .align_corners(false)
        );
        auto feats = block_fusion->forward(x3 + x4 + x5);
        
        // 头部网络
        auto heatmap = heatmap_head->forward(feats);
        auto keypoints = keypoint_head->forward(_unfold2d(x, 8));
        
        return {feats, keypoints, heatmap};
    }


    torch::Tensor _unfold2d(torch::Tensor x, int64_t ws = 2) {
        auto sizes = x.sizes();
        x = x.unfold(2, ws, ws).unfold(3, ws, ws)
            .reshape({sizes[0], sizes[1], sizes[2]/ws, sizes[3]/ws, ws*ws});
        return x.permute({0, 1, 4, 2, 3}).reshape({sizes[0], -1, sizes[2]/ws, sizes[3]/ws});
    }

private:
    // Submodules
    torch::nn::InstanceNorm2d norm{nullptr};
    torch::nn::Sequential skip1{nullptr}, block1{nullptr}, block2{nullptr}, 
                          block3{nullptr}, block4{nullptr}, block5{nullptr}, 
                          block_fusion{nullptr}, heatmap_head{nullptr}, 
                          keypoint_head{nullptr};
    torch::nn::Sequential fine_matcher{nullptr};
};
TORCH_MODULE(XFeatModel);