Datasets and dependencies that can be utilized by this project under copyright
of their respective owners and governed by their respective licenses. This
project also utilizes portions of the following software:

## For use of GPUSorting

Copyright (c) 2024 Thomas Smith

Available at https://github.com/b0nes164/GPUSorting under the MIT License:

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

## FastGS and SAD-GS benchmark patches

Copyright (c) 2025 fastgs. The FastGS portions of the optional benchmark
patches use the MIT permission notice and disclaimer reproduced above.
Both upstream repositories also include the original Graphdeco license
reproduced below. The SkipGS benchmark uses the separately installed
controller, copyright (c) 2026 ESIC-FAN-Lab, under the MIT license. [FastGS license](https://github.com/fastgs/FastGS/blob/44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f/LICENSE) · [SAD-GS license](https://github.com/LinjieLyu/SADGS/blob/029814fb5ed773e4a794cec5115951a64f610ab8/LICENSE) · [SkipGS license](https://github.com/ASU-ESIC-FAN-Lab/SkipGS/blob/d69d9605a18d0f6e5e493ea3d25dfd158849c63e/LICENSE)

## For use of INIRA/GRAPHDECO 3D

Copyright (C) 2023, Inria. GRAPHDECO research group. All rights reserved.

Available at https://github.com/graphdeco-inria/gaussian-splatting under the
Gaussian-Splatting License:

Inria and the Max Planck Institut for Informatik (MPII) hold all the ownership
rights on the Software named gaussian-splatting. The Software is in the
process of being registered with the Agence pour la Protection des Programmes
(APP).

The Software is still being developed by the Licensor.

Licensor's goal is to allow the research community to use, test and evaluate
the Software.

### 1. Definitions

Licensee means any person or entity that uses the Software and distributes
its Work.

Licensor means the owners of the Software, i.e Inria and MPII

Software means the original work of authorship made available under this
License ie gaussian-splatting.

Work means the Software and any additions to or derivative works of the
Software that are made available under this License.

### 2. Purpose

This license is intended to define the rights granted to the Licensee by
Licensors under the Software.

### 3. Rights granted

For the above reasons Licensors have decided to distribute the Software.
Licensors grant non-exclusive rights to use the Software for research purposes
to research users (both academic and industrial), free of charge, without right
to sublicense. The Software may be used "non-commercially", i.e., for research
and/or evaluation purposes only.

Subject to the terms and conditions of this License, you are granted a
non-exclusive, royalty-free, license to reproduce, prepare derivative works of,
publicly display, publicly perform and distribute its Work and any resulting
derivative works in any form.

### 4. Limitations

4.1 Redistribution. You may reproduce or distribute the Work only if (a) you do
so under this License, (b) you include a complete copy of this License with
your distribution, and (c) you retain without modification any copyright,
patent, trademark, or attribution notices that are present in the Work.

4.2 Derivative Works. You may specify that additional or different terms apply
to the use, reproduction, and distribution of your derivative works of the Work
("Your Terms") only if (a) Your Terms provide that the use limitation in Section
2 applies to your derivative works, and (b) you identify the specific derivative
works that are subject to Your Terms. Notwithstanding Your Terms, this License
(including the redistribution requirements in Section 3.1) will continue to
apply to the Work itself.

4.3 Any other use without of prior consent of Licensors is prohibited. Research
users explicitly acknowledge having received from Licensors all information
allowing to appreciate the adequacy between of the Software and their needs and
to undertake all necessary precautions for its execution and use.

4.4 The Software is provided both as a compiled library file and as source
code. In case of using the Software for a publication or other results obtained
through the use of the Software, users are strongly encouraged to cite the
corresponding publications as explained in the documentation of the Software.

### 5. Disclaimer

THE USER CANNOT USE, EXPLOIT OR DISTRIBUTE THE SOFTWARE FOR COMMERCIAL PURPOSES
WITHOUT PRIOR AND EXPLICIT CONSENT OF LICENSORS. YOU MUST CONTACT INRIA FOR ANY
UNAUTHORIZED USE: stip-sophia.transfert@inria.fr . ANY SUCH ACTION WILL
CONSTITUTE A FORGERY. THIS SOFTWARE IS PROVIDED "AS IS" WITHOUT ANY WARRANTIES
OF ANY NATURE AND ANY EXPRESS OR IMPLIED WARRANTIES, WITH REGARDS TO COMMERCIAL
USE, PROFESSIONNAL USE, LEGAL OR NOT, OR OTHER, OR COMMERCIALISATION OR
ADAPTATION. UNLESS EXPLICITLY PROVIDED BY LAW, IN NO EVENT, SHALL INRIA OR THE
AUTHOR BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
GOODS OR SERVICES, LOSS OF USE, DATA, OR PROFITS OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

### 6. Files subject to permissive licenses

The contents of the file utils/loss_utils.py are based on publicly available
code authored by Evan Su, which falls under the permissive MIT license.

Title: pytorch-ssim

Project code: https://github.com/Po-Hsun-Su/pytorch-ssim\
Copyright Evan Su, 2017

License: https://github.com/Po-Hsun-Su/pytorch-ssim/blob/master/LICENSE.txt (MIT)

## For use of COLMAP

Copyright (c) 2023, ETH Zurich and UNC Chapel Hill. All rights reserved.

Available at https://github.com/colmap/colmap under the BSD 3-Clause License. The Slang SIFT
(`shaders/sfm/sift.slang`, `src/engine/sfm/features.py`, following SiftGPU as COLMAP uses it),
the matching and two-view verification (`shaders/sfm/match.slang`, `src/engine/sfm/matching.py`),
the database (`src/engine/sfm/database.py`), the mapper start (`src/engine/sfm/mapper.py`) and the
undistortion (`src/engine/sfm/undistort.py`) follow its behaviour:

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.

    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.

    * Neither the name of ETH Zurich and UNC Chapel Hill nor the names of
      its contributors may be used to endorse or promote products derived
      from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

## For use of Keystone

Copyright (c) 2026 The Keystone authors

Available at https://pypi.org/project/keystone-sfm/ under the MIT License. The
Slang port in `src/engine/sfm` and `shaders/sfm` follows its GPU code:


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

## For use of Spark and three.js

Copyright (c) 2025 World Labs Technologies, Inc. and (c) 2010-2025 three.js authors,
under the MIT License. Their licence texts are in `src/aertak/web/static/vendor`.

## For use of SkyWater-Seg

The sky mask's network (`skywater_segformer_b2_fp16.onnx`, https://github.com/Vincentqyw/skywater_seg)
is not part of this repository or its installers: the program downloads it when the sky mask is first used.
Its author publishes it under the MIT License. It is a fine-tuned SegFormer, whose original weights NVIDIA
licenses for non-commercial use (https://github.com/NVlabs/SegFormer). For other uses, turn
**Mask out the sky** off.

## In the Windows installer

The installer carries CPython (Python Software Foundation License, `runtime\python\LICENSE.txt`)
and the packages the program runs on: SlangPy (Apache 2.0), NumPy and SciPy (BSD 3-Clause and
others), OpenCV (Apache 2.0), Pillow (MIT-CMU), imgui-bundle (MIT), ONNX Runtime (MIT), FastAPI and Pydantic (MIT),
Starlette and Uvicorn (BSD 3-Clause), with their dependencies, and plyfile (GPL 3.0 or later,
used to read and write `.ply` files). Each package's licence is installed with it, in its
`*.dist-info` folder under `runtime\python\Lib\site-packages`.

## Skies of the 3D viewer

The pictures in `src/engine/frontend/viewer/skies` are smaller copies of 360-degree skies from
[Poly Haven](https://polyhaven.com), in the public domain (CC0): [Kloofendal 48d Partly Cloudy](https://polyhaven.com/a/kloofendal_48d_partly_cloudy_puresky),
[Kloofendal 43d Clear](https://polyhaven.com/a/kloofendal_43d_clear_puresky), [Kloofendal Overcast](https://polyhaven.com/a/kloofendal_overcast_puresky),
[Belfast Sunset](https://polyhaven.com/a/belfast_sunset_puresky) and [Kloppenheim 02](https://polyhaven.com/a/kloppenheim_02_puresky).
