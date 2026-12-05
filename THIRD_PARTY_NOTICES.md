# 第三方素材与数据来源

OmniPlanner 自有代码采用 [MIT 许可证](LICENSE)。本文件列出的第三方代码、字体、视觉素材和数据仍适用各自上游许可；项目根许可证不替代这些条款。

## Neo Demo / StyleKit

- Neo Demo 的新野兽派视觉参考来自 **StyleKit** 的 Neo-Brutalist 风格资料，包括高对比配色、粗边框、硬阴影与直角规则；本项目将这些规则适配到 Streamlit 的页面和组件中。
- 原项目：[AnxForever/stylekit](https://github.com/AnxForever/stylekit)。
- 原风格：[Neo-Brutalist](https://www.stylekit.top/styles/neo-brutalist)；[风格定义源码](https://github.com/AnxForever/stylekit/blob/main/lib/styles/neo-brutalist.ts)。
- 上游许可：[MIT](https://github.com/AnxForever/stylekit/blob/main/LICENSE)，版权声明为 Copyright (c) 2026 AnxForever。原许可声明保留于本文件末尾。
- 不分发工作区外层的 StyleKit 风格包，也不将当前 Streamlit 界面描述为原站的完整模板。

## 初版 Demo / Full 的设计技能参考

[Sleepwal/Skills](https://github.com/Sleepwal/Skills)

## Molten Ink Template

- 作者：Kedhareswer Naidu；模板名称：Molten Ink Template，经 21st.dev 获取。
- 原模板展示：https://kedhar-components.pages.dev/#molten-ink-template
- 作者：https://kedhar.pages.dev
- 原模板下载：https://kedhar-components.pages.dev/source/molten-ink-template.zip
- 模板名称可在 21st.dev 检索；以上原作者演示与下载页是来源入口。
- 本地许可：[MIT 原文](assets/molten/MOLTEN-LICENSE.txt)。

Full Molten 将流墨 shader 等视觉表达适配为 Streamlit + 原生 WebGL；不是完整原 React 模板。原模板相机图片没有纳入项目。

## 字体与状态球

- Barlow Condensed，The Barlow Project Authors：[项目](https://github.com/jpt/barlow)，随文件保留 [SIL OFL 1.1](assets/molten/FONT-LICENSE.txt)。
- Morph Orb：21st 作者 **@nrmk13**，[原组件页面](https://preview.21st.dev/%40nrmk13/components/morph-orb) 标注 MIT License，14 shapes / 6 states / 4 looks 与开发期提供的片段一致。本项目将状态表达适配为原生 WebGL，不将其声称为独创；原片段没有独立版权头，发布前应继续核对原下载内容的版权通知。

## SciFact / BEIR

- 原研究：[SciFact](https://github.com/allenai/scifact)、[BEIR](https://github.com/beir-cellar/beir)。
- 数据分发：[BeIR/scifact](https://huggingface.co/datasets/BeIR/scifact)、[qrels](https://huggingface.co/datasets/BeIR/scifact-qrels)。分发卡标注 CC BY-SA 4.0，具体内容与使用条件以数据源为准。
- 本项目将 corpus 转为 Markdown，把 queries/qrels 转成评测 JSON；保留原始文档/查询 ID 与来源标记。完整 corpus 在本地生成并被忽略，不随仓库分发。
- 已保留的实验查询与标注属于上述数据的转换结果，不归入本项目 MIT 代码许可证；再分发需同时遵守其来源条款。
- 安全案例为项目自建。AgentDojo 仅作威胁与评测设计参考，使用范围见 [安全评测说明](evaluation/security/README.md)。

## 其他内容

rag_doc 中的小型规范文档是开发用知识样例，不应当作真实组织政策或专业建议；发布前仍需作者确认其来源和公开权限。第三方 Python 库的许可由各上游维护，uv.lock 记录实际依赖版本。

## StyleKit 许可声明

以下保留 StyleKit 上游的 MIT 声明，适用于上述来源资料，不改变其他第三方内容的许可。

```text
MIT License

Copyright (c) 2026 AnxForever

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
