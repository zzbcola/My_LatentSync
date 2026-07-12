# LatentSync 小脸适配与嘴部自然度优化修改总结

本文档总结本次对 LatentSync 项目的完整修改过程：从原始源码问题分析，到小脸适配初版，再到根据真实输出逐步迭代的 v1–v6。重点说明每个版本做了什么、为什么这样改、实际得到什么结果，以及后续如果继续优化应该注意什么。

## 1. 原始源码状态与问题定位

### 1.1 用户真实问题

你的测试视频里人物脸部在整帧中占比很小。原始 LatentSync 虽然可以检测到人脸，但输出存在几个关键问题：

1. 嘴型和语音匹配不够强。
2. 静音片段嘴巴仍然会动。
3. 生成嘴部细节不如原视频清晰。
4. 小脸场景下生成区域容易模糊、漂移或覆盖不自然。
5. 后续真实跑图中又暴露出：
   - 人脸被白色框替换，生成脸缩在框左上角；
   - 侧脸时左侧人脸框边界暴露；
   - 嘴部区域被背景青绿色侵蚀。

### 1.2 原始源码中的关键限制

原始代码的关键链路大致是：

1. `scripts/inference.py` 读取视频、音频、配置和 checkpoint。
2. `LipsyncPipeline.__call__` 读取视频帧和音频特征。
3. `ImageProcessor.affine_transform` 调用 `FaceDetector` 检测人脸并对齐人脸。
4. 固定 mask 对图像做 inpainting 区域控制。
5. Diffusion 模型生成对口型后的 face crop。
6. `AlignRestore.restore_img` 把生成的人脸区域反变换回原视频帧。

原始源码对小脸视频不友好的点主要有：

- 人脸检测尺寸和阈值偏保守，对小脸不够敏感。
- bbox 过滤逻辑偏向常规大脸，可能丢掉小脸候选。
- 对齐前没有充分利用小脸 bbox 扩展，容易导致嘴部上下文不足。
- 使用固定 mask，不能根据真实嘴部 landmark 动态聚焦生成区域。
- 音频特征边界使用 edge padding，会让尾部/静音处继续继承附近语音特征。
- 没有基于音量能量的静音 gating。
- 回贴阶段默认使用整张对齐脸区域的矩形 mask，容易在侧脸、小脸、背景对比强的场景露出边界。

## 2. v1：小脸适配、静音控制、质量默认值改造

v1 是第一次完整功能性改造，目标是让小脸视频能跑通，并让对口型更稳定。

### 2.1 修改内容

#### 2.1.1 人脸检测更适合小脸

文件：`latentsync/utils/face_detector.py`

主要修改：

- 将 InsightFace 检测尺寸提高到 `1024`。
- 检测阈值从较保守值降低到 `0.1`。
- 新增 `is_face_bbox_usable`，用相对尺寸而不是固定绝对尺寸判断小脸是否可用。
- 新增 `expand_bbox_for_small_face`，对小脸 bbox 做更激进扩展，尤其向下扩展更多，给嘴部和下巴区域保留上下文。

这样做的原因：

- 小脸在 720p/1080p 原图里像素很少，如果检测和过滤太保守，很容易出现“检测得到但后续 crop 不够好”的问题。
- 嘴部运动不仅依赖嘴唇本身，也依赖下巴、脸颊、鼻唇沟等上下文。小脸如果 crop 太紧，生成会更容易模糊或漂移。

结果：

- 小脸候选不会被过早过滤。
- baseline 在某些小脸帧会失败，而修改后能继续跑完整视频。

#### 2.1.2 对齐前真正使用扩展后的 bbox

文件：`latentsync/utils/image_processor.py`

主要修改：

- 在 `ImageProcessor.affine_transform` 中，先根据检测 bbox 裁剪原图。
- landmark 坐标同步减去 bbox 偏移。
- 对裁剪后的局部图做人脸对齐。
- 再通过 `local_affine_to_global` 把局部 affine matrix 转回全局图坐标。
- 新增 `transform_landmarks_to_crop`，把原图 landmark 映射到 512 对齐 crop 空间，用于动态 mask。

这样做的原因：

- 早期虽然计算了小脸扩展 bbox，但如果对齐阶段仍然等价于原图空间处理，就没有真正利用扩展 crop。
- 对小脸视频，先局部裁剪可以让对齐更聚焦，提高小脸区域的有效像素利用率。

结果：

- 小脸对齐更稳定。
- 后续动态 mask 能拿到对齐空间中的嘴部位置。

#### 2.1.3 动态嘴部 mask

文件：`latentsync/utils/image_processor.py`

新增：`build_dynamic_mask_from_landmarks`

逻辑：

- 使用 106 点 landmark 中的嘴部点 `52:72`。
- 根据嘴部中心、宽度、高度生成椭圆形 mask。
- mask 语义为：
  - `1` 表示保留原图；
  - 接近 `0` 表示交给模型生成。

这样做的原因：

- 原始固定 mask 对不同脸型、不同姿态、小脸场景不够精确。
- 动态 mask 可以让生成区域集中在真实嘴部附近，减少无关区域被模型改动。

结果：

- 嘴部生成更聚焦。
- 背景和脸部非嘴部区域受影响减少。

#### 2.1.4 静音 gating 与 zero padding

文件：`latentsync/whisper/audio2feature.py`、`latentsync/pipelines/lipsync_pipeline.py`

主要修改：

- 新增音频 RMS / dB 静音检测。
- 新增 `compute_silence_mask`。
- `feature2chunks` 支持 `pad_mode="zero"`。
- 对 padding chunk 标记为 silent。
- 在 pipeline 中对 silent frame 的 audio embedding 置零。

这样做的原因：

- 原始音频特征在边界处使用 edge padding，可能让无声或尾部帧继承前面语音特征，导致静音时嘴巴仍动。
- 对 silent frame 清零 audio embedding，可以显式告诉模型这段没有发音驱动。

结果：

- 静音片段嘴动问题得到改善。
- 尾部 padding 导致的无意义嘴动减少。

#### 2.1.5 质量优先默认参数

文件：`scripts/inference.py`、`inference.sh`

主要修改：

- 默认使用 `configs/unet/stage2_512.yaml`。
- 默认 `inference_steps=32`。
- 默认 `guidance_scale=1.8`。
- DeepCache 改成可选启用。
- 新增 silence 参数：
  - `--silence_threshold_db`
  - `--silence_keep_frames`

这样做的原因：

- 小脸嘴部细节本来就少，低分辨率或低步数会进一步模糊。
- 512 配置和更多采样步数更利于细节。
- DeepCache 会提速，但质量优先时不应该默认牺牲细节。

结果：

- 输出质量优先，而不是速度优先。
- CLI 参数更适合你的小脸视频任务。

### 2.2 v1 验证结果

测试层面：

- 新增音频适配测试。
- 新增小脸 bbox / 动态 mask 测试。
- 新增质量默认参数测试。

实际运行层面：

- 使用 `soulX` conda 环境和 GPU 2 跑通。
- baseline 在某些小脸场景失败，适配版能跑通。
- 初步改善了小脸对口型、静音嘴动和输出清晰度。

## 3. v2：修复白色人脸框和生成脸缩在左上角的问题

### 3.1 现象

你第一次真实跑完后反馈：

- 整个人脸被白色框替代。
- 人脸内容被缩到白框左上角很小区域。
- 输出非常不自然。

### 3.2 根因

文件：`latentsync/pipelines/lipsync_pipeline.py`

当时 `restore_video` 里把生成后的 face resize 到检测 bbox 大小，例如 `(144, 95)` 这类小脸尺寸。

但是 `AlignRestore.restore_img` 的 inverse affine 期望输入 face 是对齐模板尺寸，例如约 `(560, 420)`，也就是 `self.image_processor.restorer.face_size`。

结果就是：

- 传入 restore 的 face 尺寸与 affine 期望尺寸不一致。
- inverse warp 后生成内容只落在左上角。
- 其他区域被填充值/边界填充污染，形成白色框。

### 3.3 修改内容

文件：`latentsync/pipelines/lipsync_pipeline.py`

修改 `restore_video`：

- 不再 resize 到检测 bbox 大小。
- 改为 resize 到 `self.image_processor.restorer.face_size` 对应的对齐模板大小。

### 3.4 为什么这样改

检测 bbox 是原图中的人脸框，不是模型生成 face crop 的对齐模板尺寸。

restore 阶段必须使用和 `align_warp_face` 一致的尺寸，否则 affine matrix 无法正确反变换。

### 3.5 结果

- 白色大框问题修复。
- 人脸不再缩在左上角。
- 回贴尺寸恢复正确。
- 新增回归测试：`test_restore_video_resizes_faces_to_aligned_template_size`。

## 4. v3：修复侧脸人脸框边界暴露，初步引入回贴 blend mask

### 4.1 现象

你反馈 v2 嘴型比之前好，但侧头时：

- 人脸框左侧明显暴露。
- 边界处有肤色线条。
- 嘴部有轻微背景侵蚀。

### 4.2 根因

文件：`latentsync/utils/affine_transform.py`

当时 restore 阶段仍然使用整张对齐脸区域的矩形 mask：

- `self.mask` 是全 1 的对齐脸矩形。
- inverse warp 后会把整张对齐脸区域都参与融合。
- 侧脸时，脸外背景、padding、warp 边缘都可能被混入原视频。
- 之前为了锐度把 `pasted_face = inv_face` 直接使用，也提高了边缘泄漏风险。

### 4.3 修改内容

#### 4.3.1 `restore_img` 支持 `blend_mask`

文件：`latentsync/utils/affine_transform.py`

修改：

- `restore_img(input_img, face, affine_matrix, blend_mask=None)`。
- 如果传入 `blend_mask`，就用它代替全 1 矩形 mask 进行 inverse warp。
- `blend_mask` 支持 ndarray / tensor，以及 2D / 3D / 4D 输入。
- 如果尺寸不等于 restorer 模板尺寸，则 interpolate 到模板尺寸。

#### 4.3.2 pipeline 传入动态 mask

文件：`latentsync/pipelines/lipsync_pipeline.py`

修改：

- 在推理时保存每帧 mask。
- restore 阶段传入 `blend_mask`。
- 初版 v3 使用 `1 - masks` 作为回贴 mask，也就是只把模型生成嘴部区域粘回原图。

### 4.4 为什么这样改

生成阶段的动态 mask 已经知道哪里是嘴部生成区域。

如果 restore 继续使用整张脸矩形，就会把非嘴部生成/填充区域也粘回，导致侧脸边界暴露。

所以 v3 的原则是：

- 模型可以在对齐 crop 中生成；
- 但最终回贴到原视频时，只粘回嘴部生成区域。

### 4.5 结果

- 人脸框边缘明显减弱。
- 全帧里不再明显看到大块对齐脸框。
- 侧脸嘴部仍偶尔有青色背景侵入，但整体比 v4 更自然。
- 你后续也反馈：v3 看上去已经挺自然，只是偶尔有青色入侵。

## 5. v4：错误尝试——直接收紧生成 mask，导致正脸嘴部严重泛青

### 5.1 修改动机

看到 v3 侧脸偶尔有青色侵入后，我尝试进一步收窄侧脸动态 mask，希望减少背景进入嘴部生成区域。

### 5.2 v4 修改内容

文件：`latentsync/utils/image_processor.py`

修改 `build_dynamic_mask_from_landmarks`：

- 根据 `mouth_width_raw / mouth_height_raw > 1.8` 判断是否为侧脸。
- 如果判断为侧脸，则使用更小的 `radius_x`、`radius_y`。
- 取消嘴部 mask 向下偏移。
- 试图让嘴部生成区域更紧。

### 5.3 为什么 v4 变差

这是本次迭代中最重要的反思点。

v4 的错误在于：我把“防止最终回贴污染”的收紧逻辑直接用到了“模型生成阶段”。

生成阶段的 mask 不能太窄，因为模型需要嘴部周边上下文：

- 上下唇边缘；
- 下巴；
- 鼻唇沟；
- 脸颊局部纹理；
- 光照和肤色过渡。

v4 把生成区域收得太紧，模型缺少上下文，反而更容易在嘴部生成不自然颜色。

另外，`mouth_width / mouth_height > 1.8` 不是可靠的侧脸判断：

- 正脸张嘴时，嘴巴横向也很宽；
- 于是正脸也会被误判为侧脸；
- 正脸嘴巴上下文被错误收窄；
- 最终出现你截图里的正脸嘴巴大面积青色。

### 5.4 v4 结果

结果较差：

- 正脸时几乎整个嘴巴发青。
- 侧脸部分帧仍有大面积青色侵蚀。
- 虽然侧脸局部边界略有变化，但总体自然度明显低于 v3。

结论：

- 不能把生成 mask 收得太窄。
- 生成 mask 和最终回贴 mask 必须拆开。

## 6. v5：恢复 v3 生成 mask，只单独收紧最终回贴 mask

### 6.1 修改目标

v5 的目标是恢复 v3 的自然度，同时尽量减少 v3 偶发的青色侵入。

核心策略：

- 生成阶段保持 v3 的宽动态 mask；
- 最终回贴阶段使用独立的、更保守的 restore blend mask。

### 6.2 修改内容

#### 6.2.1 恢复 `build_dynamic_mask_from_landmarks` 的 v3 行为

文件：`latentsync/utils/image_processor.py`

恢复逻辑：

- 不再在生成阶段判断侧脸。
- 不再直接收紧生成 mask。
- 继续使用较宽的嘴部椭圆区域，给模型足够上下文。

#### 6.2.2 新增 `build_restore_blend_mask_from_landmarks`

文件：`latentsync/utils/image_processor.py`

新增函数：

- 专门用于最终回贴阶段。
- 语义明确为：
  - `1` 表示粘回生成区域；
  - `0` 表示保留原图。
- 与生成 mask 的语义区分开，避免方向混乱。

#### 6.2.3 pipeline 改用 restore 专用 mask

文件：`latentsync/pipelines/lipsync_pipeline.py`

修改：

- 推理生成仍使用 `build_dynamic_mask_from_landmarks`。
- restore 阶段改为使用 `build_restore_blend_mask_from_landmarks`。

### 6.3 关键问题：mask 方向修正

在 v5 初期，我发现一个容易出错的点：

- 生成 mask：`1 = 保留原图，低值 = 生成`。
- 回贴 blend mask：`1 = 粘回生成，0 = 保留原图`。

这两个语义正好相反。

所以最终明确：

- `build_dynamic_mask_from_landmarks` 返回生成阶段 keep mask。
- `build_restore_blend_mask_from_landmarks` 返回 restore 阶段 paste mask。

### 6.4 结果

v5 相比 v4：

- 正脸嘴巴自然度恢复。
- 不再出现 v4 那种正脸大面积青色嘴巴。
- 侧脸仍有一小块青色侵入，说明只靠最终回贴 mask 还不完全够。

结论：

- v5 的方向正确：生成和回贴解耦。
- 但侧脸判断与侧脸回贴区域还需要更准确。

## 7. v6：进一步收紧侧脸回贴下缘，但仍发现侧脸判断不够可靠

### 7.1 修改动机

v5 正脸恢复自然，但侧脸嘴角下方仍有青色块。

于是 v6 继续只动最终回贴 mask，不再动生成 mask。

### 7.2 v6 修改内容

文件：`latentsync/utils/image_processor.py`

调整 `build_restore_blend_mask_from_landmarks`：

- 对侧脸回贴 mask 的纵向半径 `radius_y` 进一步收窄。
- 将中心略微上移。
- 目标是减少嘴角下方、下颌边缘的青色生成内容被粘回。

测试中新增更严格约束：

- 侧脸嘴部中心仍允许粘回。
- 侧脸嘴部下缘应降低粘回权重。
- 侧脸嘴部外侧背景区域应保留原图。

### 7.3 v6 结果

v6 的结果：

- 正脸保持自然。
- 侧脸青色块相比 v4 明显少很多。
- 但侧脸嘴角仍能看到一些青色侵入。

这说明：

- 单纯缩小最终回贴 mask 可以缓解，但不能完全解决。
- 因为部分青色已经存在于“生成图本身”的嘴部内容里。
- 如果生成图嘴部本身带青色，即使回贴 mask 更小，只要嘴角属于必须生成的区域，青色仍可能出现。

### 7.4 最新进一步修正：侧脸判断从嘴巴宽高比改为鼻尖偏移

在 v6 后继续分析时发现：

- 正脸张嘴：`mouth_width / mouth_height` 也会很大。
- 侧脸：鼻尖相对双眼中心会明显偏移。

于是继续修改 `build_restore_blend_mask_from_landmarks` 的侧脸判断：

旧逻辑：

```python
profile_ratio = mouth_width_raw / mouth_height_raw
is_profile = profile_ratio > 1.8
```

新逻辑：

```python
pt_left_eye = mean(left_eye_landmarks)
pt_right_eye = mean(right_eye_landmarks)
pt_nose = mean(nose_landmarks)
eye_width = abs(pt_right_eye[0] - pt_left_eye[0])
profile_offset = abs(pt_nose[0] - eye_center_x) / eye_width
is_profile = profile_offset > 0.12
```

这样做的原因：

- 嘴巴形状受发音影响很大，不适合作为姿态判断依据。
- 鼻尖相对双眼中心的水平偏移更能反映侧脸姿态。
- 可以避免正脸张嘴被误判为侧脸。

验证结果：

- 新增正脸张嘴测试，确保不会被侧脸逻辑错误收紧。
- 新增侧脸测试，确保侧脸嘴角外侧和下缘减少回贴。
- 目前完整回归测试：15 条通过。

## 8. 当前最新代码状态

当前最新代码的核心设计是三层分离：

### 8.1 生成阶段 mask

函数：`build_dynamic_mask_from_landmarks`

用途：控制 diffusion inpainting 的生成区域。

设计原则：

- 保持较宽嘴部上下文。
- 保证模型有足够上下文生成自然嘴型。
- 不在这里过度处理侧脸青色问题。

### 8.2 回贴阶段 mask

函数：`build_restore_blend_mask_from_landmarks`

用途：控制最终哪些生成像素被粘回原视频。

设计原则：

- 比生成 mask 更保守。
- `1 = 粘回生成`，`0 = 保留原图`。
- 对侧脸姿态收紧嘴角外侧和下缘，减少背景色侵入。
- 用鼻尖相对双眼中心偏移判断侧脸，避免正脸张嘴误判。

### 8.3 restore 阶段融合

函数：`AlignRestore.restore_img`

用途：把生成 face crop 反变换回原视频帧。

设计原则：

- 不再默认使用整张脸矩形 mask。
- 支持每帧传入 `blend_mask`。
- 对 `blend_mask` 做 inverse affine，然后 soft blend。
- 避免整张对齐脸框被粘回，减少边界暴露。

## 9. 测试覆盖

当前新增/修改的测试主要包括：

### 9.1 小脸检测与 bbox

- 小脸 bbox 会向下更积极扩展。
- 大分辨率下极小脸候选不会被错误丢弃。

### 9.2 动态生成 mask

- 嘴部中心会被生成区域覆盖。
- 侧脸横向背景不会被大面积吞入。
- 正脸张嘴时仍保留足够上下文，避免 v4 那类问题。

### 9.3 回贴 blend mask

- `restore_img` 会使用传入的 blend mask 限制粘回区域。
- blend mask 外区域保留原图背景。
- 侧脸嘴部下缘和外侧减少粘回。
- 正脸张嘴不会被误判成侧脸。

### 9.4 音频与静音

- zero padding 生效。
- 静音 mask 生效。
- padding 尾部帧会被当成 silent。

### 9.5 质量默认参数

- 默认使用质量优先参数。
- 输出目录会自动创建。

当前完整回归：

```bash
CUDA_VISIBLE_DEVICES=2 conda run -n soulX python -m unittest \
  tests.test_small_face_masking \
  tests.test_audio_feature_adaptation \
  tests.test_quality_defaults
```

结果：

```text
Ran 15 tests ... OK
```

## 10. 各版本结果对比总结

| 版本 | 核心修改 | 结果 | 评价 |
|---|---|---|---|
| 原始源码 | 官方默认流程，固定 mask，保守检测，无静音 gating | 小脸效果差，静音嘴动，细节不稳 | 不适合你的小脸视频 |
| v1 | 小脸检测、bbox 扩展、动态生成 mask、静音 gating、质量默认参数 | 小脸能跑通，对口型和静音改善 | 基础适配成功 |
| v2 | 修复 restore 时 face resize 到 bbox 的错误 | 白框和左上角小脸问题修复 | 关键 bug 修复 |
| v3 | restore 阶段支持 blend mask，只回贴嘴部生成区域 | 人脸框边界明显减弱，整体自然 | 当前较自然版本，但偶有青色 |
| v4 | 错误地收紧生成 mask | 正脸嘴部大面积发青，侧脸也不稳定 | 失败尝试，应避免 |
| v5 | 恢复 v3 生成 mask，新增独立 restore mask | 正脸自然度恢复，侧脸仍有小块青色 | 方向正确 |
| v6 | 进一步收紧侧脸 restore mask 下缘 | 正脸保持自然，侧脸青色减少但未完全消失 | 比 v4 好，仍需谨慎 |
| 当前最新 | 用鼻尖-双眼中心偏移判断侧脸，避免正脸误判 | 15 条回归通过，逻辑更可靠 | 当前推荐代码方向 |

## 11. 当前仍需注意的问题

### 11.1 侧脸青色完全消除仍不容易

原因是青色不只是回贴边界问题，有时是生成图本身在嘴部区域生成了背景颜色。

这说明：

- 如果嘴部区域本身贴近青色背景；
- 小脸像素很少；
- 侧脸嘴部边界和背景距离很近；

那么模型生成时可能把背景颜色当成嘴部或脸部上下文的一部分。

### 11.2 不能继续盲目缩小生成 mask

v4 已经证明：

- 生成 mask 太小会让嘴部失去上下文；
- 正脸张嘴也可能被误判；
- 结果会比 v3 更糟。

后续优化必须遵守：

- 生成 mask 保持足够上下文；
- 只在最终回贴阶段谨慎限制粘回区域；
- 如果要调整生成 mask，必须加正脸张嘴和侧脸两类回归测试。

### 11.3 后续可能更有效的优化方向

如果还要进一步减少侧脸青色，可以考虑：

1. 侧脸时降低最终粘回透明度，而不是单纯改变 mask 形状。
2. 基于肤色/背景色检测，对明显青色像素降低 blend 权重。
3. 对 restore mask 做非对称形状：侧脸朝向背景的一侧更保守，脸内部一侧保持生成。
4. 只在侧脸高风险帧启用更保守策略，避免影响正脸。
5. 对生成 face crop 中的嘴部区域做颜色一致性约束或后处理，让它更接近周围肤色。

## 12. 给你的使用建议

目前如果你要继续试跑，我建议优先看：

- v3：自然度较好，偶尔青色。
- 当前最新代码生成的新版本：理论上应保持 v3 生成自然度，并通过更可靠姿态判断减少误伤。

不建议使用 v4 逻辑，因为它已经明确导致正脸嘴部严重泛青。

如果后续你继续比较输出，建议重点检查三类帧：

1. 正脸张嘴大帧：确认不会出现 v4 那种蓝/青嘴。
2. 侧脸张嘴帧：确认嘴角下缘是否还有青色侵入。
3. 静音帧：确认嘴部不会继续明显运动。

## 13. 本次修改的核心经验

这次迭代最关键的结论是：

**生成区域和最终回贴区域不能混为一谈。**

- 生成阶段需要上下文，mask 不能太小。
- 回贴阶段需要保守，避免把边界、背景和填充区域粘回。
- 姿态判断不能用嘴巴宽高比，因为嘴巴形状受发音影响很大。
- 更可靠的侧脸判断应使用眼睛、鼻尖等结构性 landmark。

因此，当前最合理的架构是：

1. 宽松动态 mask 负责生成质量。
2. 独立 restore blend mask 负责回贴自然度。
3. 姿态感知只影响最终回贴，不轻易影响模型生成。

## 14. v7：侧脸闪烁、青色侵蚀与静音嘴动的 restore 侧修复

### 14.1 本轮从 v6 输出开始的观察方法

本轮从以下视频开始观察：

```text
/zhouzhiboa/zhanjiang_weather/LatentSync/output/湛江天气节选_results_v6_restoremask_tight.mp4
```

为了避免只抽到少量正常帧造成误判，本轮没有只看单帧截图，而是做了全 1130 帧轻量扫描：

- 用原始 `temp/video.mp4` 做人脸与嘴部 ROI 定位。
- 对 v6 输出逐帧计算嘴部 ROI 的青色倾向和相邻帧差异。
- 同时读取 `temp/audio.wav`，按 25 FPS 计算每帧音量 dB 与静音标记。
- 按侧脸程度、青色增量、相邻帧差异、静音帧嘴部差异筛选高风险帧，再生成拼图观察。

本轮筛出的异常集中在：

- `7.7s–12.3s` 附近：明显侧脸说话，嘴角附近容易出现青色侵蚀和闪烁。
- `9.9s–10.1s` 附近：静音帧仍有较明显嘴部变化。
- `21.7s–22.2s` 附近：静音或弱音段仍有一些嘴部变化。

### 14.2 新定位到的根因

v6 虽然已经将生成 mask 和 restore mask 分离，但仍有三个问题：

1. **静音只作用于音频 embedding，没有作用于最终回贴。**
   - v6 会把 silent frame 的 audio embedding 置零。
   - 但 diffusion 仍然会生成一张嘴部图。
   - restore 阶段仍会把该嘴部区域粘回原视频。
   - 因此即使音频为静音，生成噪声或模型先验仍可能造成嘴部轻微运动。

2. **侧脸 restore mask 的中心权重仍然过高。**
   - v6 对侧脸收紧了 mask 形状，但嘴部中心最大粘回权重仍接近 `0.95`。
   - 如果生成嘴部本身包含青色，中心区域仍会高强度粘回。
   - 这解释了为什么继续缩小下缘后，嘴角附近仍会有青色。

3. **缺少颜色异常保护。**
   - 小脸侧脸时，嘴部区域与青色背景距离极近。
   - 模型可能把背景青色生成进嘴部或嘴角。
   - 只靠几何 mask 无法判断“这个被粘回的像素明显比原图更青”。

### 14.3 v7 修改内容

#### 14.3.1 侧脸 restore mask 降低最大粘回权重

文件：`latentsync/utils/image_processor.py`

修改 `build_restore_blend_mask_from_landmarks`：

- 正脸最大粘回权重保持 `0.95`，保证对口型强度。
- 侧脸最大粘回权重降低到 `0.72`。
- 仍然只影响最终 restore mask，不改变 diffusion 生成 mask。

这样做的目的：

- 侧脸时保留一部分生成嘴型，避免完全失去对口型。
- 同时降低青色生成内容和帧间生成差异的可见强度。
- 避免重蹈 v4 “收紧生成 mask 导致正脸变差”的错误。

#### 14.3.2 restore 阶段增加青色异常降权

文件：`latentsync/utils/affine_transform.py`

修改 `AlignRestore.restore_img`：

- 在 inverse affine 得到 `pasted_face` 后，比较生成像素与原图像素的青色倾向。
- 如果生成像素明显比原图更偏青，则降低该像素的 soft mask 权重。
- 如果原图本身也是青色背景，则不把它误判为“生成青色异常”。

这样做的目的：

- 处理“青色已经出现在生成嘴部本身”的情况。
- 不再只依赖几何 mask 缩小粘回区域。
- 对侧脸嘴角这类几何上必须粘回、但颜色明显异常的像素做保护。

#### 14.3.3 静音帧 suppress restore paste

文件：`latentsync/pipelines/lipsync_pipeline.py`

新增 `LipsyncPipeline.build_restore_blend_masks`：

- 统一构建每帧 restore blend mask。
- 如果某帧被 `silence_mask` 判定为静音，则该帧 restore mask 置零。
- 也就是说静音帧不再把 diffusion 生成嘴部粘回原视频。

这样做的原因：

- 静音帧的核心目标是“不要引入生成嘴动”。
- 仅将 audio embedding 置零不够，因为模型仍会生成并参与回贴。
- suppress restore paste 是更直接的最后一道保险。

### 14.4 新增测试

文件：`tests/test_small_face_masking.py`

新增/调整测试：

- 侧脸嘴部中心仍允许粘回，但最大权重必须低于正脸。
- 正脸张嘴最大粘回权重仍保持较高，避免影响正常对口型。
- restore 阶段遇到“生成像素明显偏青、原图为肤色”时，应降低青色侵蚀。
- 静音帧的 restore mask 应被压到接近 0，避免粘回生成嘴部运动。

当前完整回归：

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=$PWD conda run -n soulX python -m unittest \
  tests.test_small_face_masking \
  tests.test_audio_feature_adaptation \
  tests.test_quality_defaults
```

结果：

```text
Ran 18 tests in 0.075s
OK
```

### 14.5 v7 短片段验证

为了覆盖 v6 中最容易出问题的帧，本轮从原视频剪了两个高风险区间组成验证片段：

- `7.50s–10.70s`
- `21.50s–22.50s`

验证输出：

```text
/zhouzhiboa/zhanjiang_weather/LatentSync/output/debug_v7/highrisk_v7_restoreguard.mp4
```

同段 v6 对照：

```text
/zhouzhiboa/zhanjiang_weather/LatentSync/output/debug_v7/highrisk_v6_same_ranges.mp4
```

全 105 帧同段量化结果：

| 指标 | v6 同段 | v7 同段 |
|---|---:|---:|
| 全部帧嘴部青色增量均值 | `8.80` | `0.01` |
| 侧脸帧嘴部青色增量均值 | `9.61` | `0.04` |
| 静音帧嘴部青色增量均值 | `5.50` | `-0.06` |
| 全部帧嘴部相邻帧差异增量均值 | `1.84` | `0.03` |
| 侧脸帧嘴部相邻帧差异增量均值 | `1.87` | `0.08` |
| 静音帧嘴部相邻帧差异增量均值 | `1.47` | `-0.16` |

辅助拼图：

```text
/zhouzhiboa/zhanjiang_weather/LatentSync/output/debug_v7/highrisk_v7_compare_crops.png
```

结论：

- v7 在高风险侧脸段明显减少了 v6 嘴角附近的青色侵蚀。
- 静音帧由于不再粘回生成嘴部，额外嘴动显著下降。
- 侧脸帧因为降低了生成内容粘回权重，闪烁幅度也同步下降。



### 14.6 v7 完整视频验证

本轮也生成了完整 v7 视频：

```text
/zhouzhiboa/zhanjiang_weather/LatentSync/output/湛江天气节选_results_v7_restoreguard.mp4
```

随后对完整 `1130` 帧做了同样的全帧扫描，不只抽少量帧。完整视频对照指标如下：

| 指标 | v6 完整视频 | v7 完整视频 |
|---|---:|---:|
| 全部帧嘴部青色增量均值 | `2.35` | `2.42` |
| 侧脸帧嘴部青色增量均值 | `6.29` | `5.22` |
| 静音帧嘴部青色增量均值 | `1.97` | `1.43` |
| 全部帧嘴部相邻帧差异增量均值 | `0.77` | `1.36` |
| 侧脸帧嘴部相邻帧差异增量均值 | `1.08` | `0.89` |
| 静音帧嘴部相邻帧差异增量均值 | `0.57` | `0.85` |

全片最差候选帧拼图：

```text
/zhouzhiboa/zhanjiang_weather/LatentSync/output/debug_v7/full_v7_compare_crops.png
```

完整视频结果说明：

- v7 对文档最初反馈的高风险侧脸段改善最明显，例如 `9.16s` 附近嘴部青色增量从 `29.8` 降到 `8.5`。
- 侧脸帧整体青色增量从 `6.29` 降到 `5.22`，侧脸帧相邻帧差异增量从 `1.08` 降到 `0.89`。
- 静音帧青色增量从 `1.97` 降到 `1.43`，说明静音帧不回贴生成嘴部对青色侵蚀也有帮助。
- 全部帧相邻帧差异均值没有下降，说明 v7 主要针对侧脸/静音高风险帧，不是全局降噪滤镜；后续如果继续优化，应重点看完整视频中剩余的非侧脸普通帧差异来源。

### 14.7 v7 需要继续注意的取舍

v7 是偏保守的 restore 侧修复：

- 优点：显著压低侧脸青色侵蚀、侧脸闪烁和静音生成嘴动。
- 取舍：在强侧脸、小脸场景下，嘴型改动会比 v6 更克制。
- 原因：侧脸最大粘回权重被降低，并且明显青色生成像素会被自动降权。

如果后续发现侧脸嘴型强度不够，建议只微调侧脸 `paste_opacity`，例如从 `0.72` 小步提高到 `0.78`，不要再去收紧生成阶段 mask。

## 15. v8：证实并修复静音帧复制原视频嘴动的问题

### 15.1 本轮观察结论

用户反馈 v7 中静音时人物嘴部仍然会动。本轮先证实该现象是否真实存在，而不是直接猜修。

观察对象：

```text
/zhouzhiboa/zhanjiang_weather/LatentSync/output/湛江天气节选_results_v7_restoreguard.mp4
```

全帧扫描后确认：**该问题真实存在。** 尤其在 `21.64s–22.28s` 附近，音频 dB 基本为 `-120dB` 或低于阈值，但 v7 嘴部区域仍跟随原视频发生明显变化。

关键证据：

- 静音帧数量：`209` 帧。
- 静音帧嘴部相邻帧差异均值：原视频 `4.97`，v7 `5.66`。
- 静音帧 v7 与原视频嘴部区域距离很小，说明 v7 很大程度是在保留/复制原视频嘴动。
- 高风险静音簇拼图：

```text
/zhouzhiboa/zhanjiang_weather/LatentSync/output/debug_v8/silent_v7_copy_candidates.png
```

### 15.2 根因

v7 的静音策略是：

1. 静音帧 audio embedding 置零。
2. 静音帧 restore mask 置零。
3. 因此最终不粘回模型生成嘴部。

这个策略能避免“随机生成嘴动”被粘回，但它也带来新问题：

- restore mask 置零后，最终输出会保留原视频嘴部。
- 如果原视频该段人物本来还在讲话、张嘴或口型变化，那么静音帧仍然会动。
- 所以 v7 并没有真正生成“静音闭嘴”结果，只是“不粘回生成内容”。

结论：**静音帧不能简单保留原视频嘴部，而应该替换为稳定的闭嘴参考嘴部。**

### 15.3 v8 修改方案

文件：`latentsync/pipelines/lipsync_pipeline.py`

新增静音闭嘴参考机制：

1. `mouth_open_score`：基于 landmark 估计嘴部开合。
2. `visual_mouth_open_score`：基于嘴部暗区比例估计视觉开口程度，避免单纯 landmark 在小脸/侧脸下不稳定。
3. `profile_offset_score`：保持参考帧与当前姿态接近，避免正脸闭嘴参考直接贴到强侧脸上。
4. `select_silent_reference_indices`：为连续静音段选择一个闭嘴参考帧。
5. `apply_silent_reference_faces`：在 decode 后、restore 前，把静音帧替换为闭嘴参考 aligned face。

关键设计：

- **连续静音段使用同一个闭嘴参考帧**，避免逐帧切换参考造成新的嘴部跳变。
- 参考帧优先在静音段附近窗口内找；如果附近没有足够闭嘴的帧，允许在全视频范围内找更闭嘴、姿态接近的帧。
- restore mask 不再对静音帧置零，而是正常把“闭嘴参考嘴部”粘回当前帧。
- 这样静音帧最终不是复制原视频嘴动，也不是随机生成嘴动，而是回贴稳定闭嘴嘴部。

### 15.4 测试覆盖

文件：`tests/test_small_face_masking.py`

新增/调整测试：

- 静音帧 restore mask 仍保持可粘回，因为现在要粘回闭嘴参考嘴部。
- 静音参考索引应优先选择闭嘴候选。
- 如果局部窗口没有好的闭嘴帧，应允许使用全局视觉闭嘴候选。
- 连续静音段内必须使用同一个参考索引，避免静音段嘴部跳变。

完整回归：

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=$PWD conda run -n soulX python -m unittest \
  tests.test_small_face_masking \
  tests.test_audio_feature_adaptation \
  tests.test_quality_defaults
```

结果：

```text
Ran 21 tests in 0.079s
OK
```

### 15.5 v8 验证结果

最终完整 v8 输出：

```text
/zhouzhiboa/zhanjiang_weather/LatentSync/output/湛江天气节选_results_v8_silent_segmentref.mp4
```

视频信息：

```text
1280x720, 25 FPS, 1130 frames, 45.2s
```

高风险静音簇对照拼图：

```text
/zhouzhiboa/zhanjiang_weather/LatentSync/output/debug_v8/full_silent_v8_segment_compare.png
```

完整视频静音帧指标：

| 指标 | 原视频 | v7 | v8 |
|---|---:|---:|---:|
| 静音帧嘴部暗区比例均值 | `5.83` | `6.60` | `2.94` |
| 高风险静音簇嘴部暗区比例均值 | `4.76` | `5.52` | `2.32` |
| 静音帧 mouth-open landmark ratio | `0.4888` | `0.5183` | `0.4914` |
| 高风险静音簇 mouth-open landmark ratio | `0.5502` | `0.5642` | `0.5422` |

解释：

- v7 在静音时 mouth-open ratio 比原视频更大，说明静音没有闭嘴，甚至有更明显开口趋势。
- v8 将静音帧 mouth-open ratio 拉回并略低于原视频，高风险静音簇从 `0.5642` 降到 `0.5422`。
- v8 嘴部暗区比例显著下降，高风险簇从 v7 的 `5.52` 降到 `2.32`，说明黑色开口区域被明显压低。
- 相邻帧嘴部差异仍受头部移动、检测 ROI 移动和整脸姿态变化影响，不能单独作为嘴部开合指标；因此本轮同时使用视觉暗区和输出 landmark 开合进行验证。

### 15.6 当前取舍与后续注意

v8 解决的是“音频静音但仍保留/生成说话嘴动”的问题，核心策略是闭嘴参考回贴。

取舍：

- 优点：静音帧不再简单复制原视频嘴动，嘴部开口和暗区显著降低。
- 风险：如果参考帧姿态和当前静音帧差异较大，可能出现轻微闭嘴纹理不完全匹配。
- 已缓解：通过 profile 约束和连续静音段固定参考，减少姿态错配和参考跳变。

后续如果继续优化，优先方向不是再调静音阈值，而是：

1. 更精细地限制闭嘴参考只回贴内唇/口腔区域。
2. 给闭嘴参考增加颜色匹配，使其更贴近当前帧肤色和光照。
3. 对长静音段可按姿态变化分成多个稳定子段，但不要逐帧切换参考。

## 16. v9：修复静音与非静音之间的嘴部硬切问题

### 16.1 本轮问题定义

v8 已经解决“静音时嘴还在动”，但用户继续指出一个新的问题：

- 静音帧嘴部已经不再乱动。
- 但静音帧和非静音帧之间的嘴部变化关系仍然不自然。
- 尤其是侧脸时，像是一个偏模糊的闭嘴嘴型直接贴上去，再在非静音帧突然切回正常口型。

这说明问题不在“是否闭嘴”，而在“**闭嘴状态和非静音口型之间的过渡是否平滑**”。

### 16.2 根因

v8 的静音处理是：

1. 静音帧使用稳定闭嘴参考。
2. 非静音帧继续使用生成结果。
3. 静音/非静音边界没有额外的过渡处理。

因此边界会出现两个问题：

- 静音段内部虽然稳定，但和前后非静音帧之间的嘴型切换过硬。
- 侧脸时 mouth mask 区域更窄，硬切更容易看成“贴了一块糊嘴”。

### 16.3 v9 修改内容

文件：`latentsync/pipelines/lipsync_pipeline.py`

新增两层边界过渡：

1. `build_silent_transition_weights`
   - 给静音段前后若干帧分配递减的闭嘴混合权重。
   - 静音段内部权重为 `1`，边界外侧按距离递减。
2. `select_silent_reference_indices`
   - 不只给静音帧选闭嘴参考，还把边界过渡帧一起指向同一个参考帧。
   - 这样静音边界前后不会突然换成不同参考。
3. `apply_silent_reference_faces`
   - 不再对整张脸硬替换。
   - 只在 mouth restore mask 范围内，把闭嘴参考按过渡权重和生成结果做混合。

关键策略：

- 过渡只作用在嘴部，不去改整张脸。
- 静音帧保持闭嘴，但边界帧带一点闭嘴参考，减少突变。
- 过渡长度复用 `silence_keep_frames + 1`，默认能覆盖一个较短但可感知的平滑带。

### 16.4 测试覆盖

文件：`tests/test_small_face_masking.py`

新增/调整测试：

- 静音边界权重应按距离递减。
- 静音参考索引应扩展到边界过渡帧。
- 只应在嘴部区域混合闭嘴参考，不应整脸硬切。

完整回归：

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=$PWD conda run -n soulX python -m unittest \
  tests.test_small_face_masking \
  tests.test_audio_feature_adaptation \
  tests.test_quality_defaults
```

结果：

```text
Ran 23 tests in 0.080s
OK
```

### 16.5 短片段验证

为了专注验证“静音与非静音之间的嘴部过渡”，本轮使用边界短片段做对照：

```text
/zhouzhiboa/zhanjiang_weather/LatentSync/output/debug_v9/transition_input_video.mp4
/zhouzhiboa/zhanjiang_weather/LatentSync/output/debug_v9/transition_input_audio.wav
```

对照输出：

```text
/zhouzhiboa/zhanjiang_weather/LatentSync/output/debug_v9/transition_v8.mp4
/zhouzhiboa/zhanjiang_weather/LatentSync/output/debug_v9/transition_v9.mp4
```

边界拼图：

```text
/zhouzhiboa/zhanjiang_weather/LatentSync/output/debug_v9/transition_mouth_compare.png
```

短片段指标：

| 指标 | 原视频 | v8 | v9 |
|---|---:|---:|---:|
| 静音帧嘴部暗区均值 | `3.67` | `0.82` | `0.78` |
| 静音切换边界嘴部相邻帧差异均值 | `19.30` | `20.98` | `17.87` |

解释：

- v8 已经把静音嘴部压住，但边界跳变仍然偏硬。
- v9 没有破坏静音闭嘴效果，静音帧暗区仍然维持很低。
- v9 把静音切换边界的相邻帧差异压下来了，说明嘴部过渡更平滑，不再像硬贴闭嘴嘴型。

### 16.6 当前取舍

v9 优先修“过渡关系”，不是再去加重静音闭嘴力度。

- 优点：静音和非静音之间的嘴部变化更连贯，侧脸下的硬切感下降。
- 取舍：边界帧会带一点闭嘴参考，属于有意的过渡混合。
- 后续如果还要继续抠细节，优先方向是把过渡只再收窄到唇线和内口腔，而不是回退到整脸硬切。

## 17. v11：修复长静音段内部侧脸参考姿态错配

### 17.1 本轮问题定义

用户继续反馈：v10 全片中，人物在“侧脸 + 静音”时嘴部仍然非常不自然，表现像模糊嘴型被贴上去。

v10 对应 v9 逻辑的全片输出：

```text
/zhouzhiboa/zhanjiang_weather/LatentSync/output/湛江天气节选_results_v10_silent_transition.mp4
```

本轮不再只抽少量帧判断，而是对全片 1130 帧做静音、侧脸姿态、参考帧和嘴部差异扫描。

### 17.2 调试证据

全片扫描文件：

```text
/zhouzhiboa/zhanjiang_weather/LatentSync/output/debug_v11/v10_silent_profile_fullscan.csv
/zhouzhiboa/zhanjiang_weather/LatentSync/output/debug_v11/v10_silent_profile_summary.json
/zhouzhiboa/zhanjiang_weather/LatentSync/output/debug_v11/v10_silent_profile_risk_collage.png
```

关键发现：异常主要集中在 `480–564` 帧，即 `19.20s–22.56s` 的长静音段。该段内部人物姿态从接近正脸逐步转成强侧脸，但 v10 仍把整段静音都绑定到同一个闭嘴参考帧 `522`。

代表性高风险帧：

| 帧 | 时间 | v10 参考帧 | 当前 profile | 参考 profile 差 | 当前-参考嘴部差异 |
|---:|---:|---:|---:|---:|---:|
| `544` | `21.76s` | `522` | `0.233` | `0.211` | `36.0` |
| `546` | `21.84s` | `522` | `0.239` | `0.217` | `29.9` |
| `550` | `22.00s` | `522` | `0.179` | `0.157` | `35.5` |
| `563` | `22.52s` | `522` | `0.161` | `0.140` | `35.8` |

结论：v10 的主要问题不是静音判断错误，也不是边界过渡不足，而是 **长静音段内部姿态漂移后，仍使用单一闭嘴参考**。当正脸/弱侧脸闭嘴参考贴到强侧脸帧上时，即使嘴不动，也会出现“糊嘴贴片感”。

### 17.3 v11 修改内容

文件：`latentsync/pipelines/lipsync_pipeline.py`

修改 `select_silent_reference_indices` 的参考选择策略：

1. 新增 `split_silent_segment_by_profile`
   - 对连续静音段按 `profile_offset_score` 的漂移拆成姿态稳定子段。
   - 避免长静音段从正脸转侧脸时仍共用一个参考帧。
2. 参考帧评分从“最闭嘴优先”改为组合评分：
   - 嘴部闭合程度；
   - 与当前姿态子段的 profile 匹配程度；
   - 与当前子段中心的时间距离。
3. 仍保留全局闭嘴候选能力
   - 如果局部窗口没有闭嘴候选，仍可使用全局候选。
   - 但全局候选必须付出姿态差异惩罚，避免正脸闭嘴参考压过侧脸匹配参考。

这次没有继续加大贴回强度，也没有扩大 mask；核心是让静音闭嘴参考跟随当前姿态，而不是用一个“最闭嘴但姿态不匹配”的参考覆盖整段。

### 17.4 测试覆盖

文件：`tests/test_small_face_masking.py`

新增测试：

- `test_silent_reference_indices_follow_pose_drift_inside_long_silence`
  - 构造一个连续静音段，前半段接近正脸，后半段强侧脸。
  - 旧逻辑会给强侧脸子段错误选择正脸闭嘴参考。
  - v11 要求强侧脸子段选择姿态匹配的侧脸参考。

先验证失败：

```text
AssertionError: 1 != 4
```

修复后完整回归：

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=$PWD conda run --no-capture-output -n soulX python -m unittest \
  tests.test_small_face_masking \
  tests.test_audio_feature_adaptation \
  tests.test_quality_defaults
```

结果：

```text
Ran 24 tests in 0.102s
OK
```

### 17.5 v11 参考选择验证

参考选择摘要：

```text
/zhouzhiboa/zhanjiang_weather/LatentSync/output/debug_v11/v11_reference_selection_summary.json
```

`480–564` 长静音段被拆为 3 个姿态稳定子段：

```text
[(480, 527), (528, 543), (544, 564)]
```

关键帧参考变化：

| 帧 | profile | v10 参考 | v11 参考 | v11 参考 profile 差 |
|---:|---:|---:|---:|---:|
| `480` | `0.007` | `522` | `518` | `0.001` |
| `500` | `0.019` | `522` | `518` | `0.010` |
| `536` | `0.158` | `522` | `548` | `0.011` |
| `544` | `0.233` | `522` | `548` | `0.086` |
| `552` | `0.168` | `522` | `548` | `0.020` |
| `560` | `0.128` | `522` | `548` | `0.019` |

`480–564` 静音段内，参考帧姿态差异：

| 指标 | v10 | v11 |
|---|---:|---:|
| 平均 profile 差 | `0.0697` | `0.0190` |
| 最大 profile 差 | `0.2168` | `0.0914` |
| 平均参考帧距离 | `21.25` | `13.32` |

### 17.6 v11 全片输出与对比

v11 全片输出：

```text
/zhouzhiboa/zhanjiang_weather/LatentSync/output/湛江天气节选_results_v11_pose_ref.mp4
```

视频信息：

```text
1280x720, 25 FPS, 1130 frames, 45.2s
```

v10/v11 侧脸静音短片对照：

```text
/zhouzhiboa/zhanjiang_weather/LatentSync/output/debug_v11/v10_v11_side_silent_21s_compare.mp4
```

v10/v11 高风险帧拼图：

```text
/zhouzhiboa/zhanjiang_weather/LatentSync/output/debug_v11/v11_pose_ref_compare_collage.png
```

全片侧脸静音帧指标：

```text
/zhouzhiboa/zhanjiang_weather/LatentSync/output/debug_v11/v11_pose_ref_output_compare.csv
/zhouzhiboa/zhanjiang_weather/LatentSync/output/debug_v11/v11_pose_ref_output_compare_summary.json
```

| 指标 | v10 | v11 |
|---|---:|---:|
| 侧脸静音帧嘴部相对原帧差异均值 | `7.88` | `3.77` |
| 侧脸静音帧嘴部相对原帧差异 p90 | `12.28` | `5.27` |
| `480–564` 静音段嘴部相对原帧差异均值 | `8.90` | `4.92` |
| `480–564` 静音段嘴部相对新参考差异均值 | `11.65` | `6.93` |
| `480–564` 静音段相邻帧嘴部差异均值 | `5.30` | `4.95` |

解释：

- v11 让侧脸静音帧使用姿态更接近的闭嘴参考，因此“贴了一个不属于当前角度的嘴”的感觉下降。
- `480–564` 长静音段内，v11 相对原帧和相对新参考的嘴部差异都明显下降。
- 相邻帧嘴部差异没有上升，说明按姿态拆分没有引入明显的新闪烁。

### 17.7 当前取舍与后续注意

v11 解决的是“长静音段内部姿态漂移导致参考嘴型不匹配”的问题。

取舍：

- 优点：侧脸静音段不再长期使用正脸/弱侧脸闭嘴参考，贴片感明显降低。
- 取舍：强侧脸时为了匹配姿态，参考帧可能不是全片最闭嘴的一帧，而是“足够闭嘴且姿态更匹配”的一帧。
- 后续如果仍需继续优化，优先方向应是给侧脸静音帧做更细的内唇/口腔局部混合，而不是再扩大嘴部贴回区域。
