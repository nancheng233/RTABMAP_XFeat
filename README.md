# RTAB-Map with XFeat Feature Integration

see start.txt to start.

## 📊 Experimental Dataset

The experimental data used in this project comes from the [Multi-session](https://github.com/introlab/rtabmap/wiki/Multi-session) section of the official RTAB-Map GitHub documentation. Specifically, we use the sample database `map3_1Hz.db.zip`.

---

## 🧪 Feature Extraction Performance

![Normalized Feature Metrics](png/特征对比-归一化分组柱状图.png)

The first image presents normalized metrics comparing the speed and quantity of different feature extraction methods applied to the `map3_1Hz` dataset. This visualization helps assess the efficiency and density of each detector.

---

## 🚫 Odometry with GFTT + ORB

![GFTT + ORB Odometry](png/GFTT+ORB轨迹图对比.png)

This image shows the odometry results of RTAB-Map using only GFTT and ORB visual features. As observed, RTAB-Map fails to generate a complete trajectory under this configuration, indicating insufficient feature support for robust localization.

---

## ✅ Odometry with XFeat Support

![XFeat Odometry](png/xfeat轨迹图对比.png)

In contrast, this image demonstrates RTAB-Map's odometry performance when XFeat features are integrated under the same conditions. A complete trajectory is successfully generated, although some instability remains. Multiple trials may be required to achieve consistent results.

---

Feel free to reach out if you'd like help visualizing the metrics or comparing feature performance across sessions!
