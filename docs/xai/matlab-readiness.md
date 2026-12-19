# MATLAB readiness on the other laptop

No MATLAB installation or license is claimed verified by this module.

First check the MATLAB release and supported Python version on that laptop. Install the corresponding Engine using MathWorks instructions. Package presence alone does not demonstrate a usable license.

Run a non-starting package inventory with a fresh output filename.

    python -m backend.app.pipeline.xai.matlab_readiness --output matlab-inventory.json

Once on the licensed laptop, explicitly request the runtime checks.

    python -m backend.app.pipeline.xai.matlab_readiness --engine --output matlab-runtime.json

The script starts the Engine, records the MATLAB version, checks license existence, computes sqrt(81), tests a matrix transfer and addition, records installed products and closes the Engine in a finally block. No license numbers are requested. A license-existence check alone does not establish available checkout capacity. Actual Engine startup and computations are also required.

The script does not download weights, accept licenses or implement TFM explanations. Engine startup can take time and has no hard process timeout. Always use it locally on the intended runtime. The script preserves previous evidence by refusing to overwrite an existing output file.

After runtime readiness passes, separately verify TabPFN and TabICL weight access and predictions. Then specify the required MATLAB explanation method and build it with real runtime tests.

Official references

- [Start and stop MATLAB Engine](https://www.mathworks.com/help/matlab/matlab_external/start-the-matlab-engine-for-python.html)
- [MATLAB license checks and limitations](https://www.mathworks.com/help/matlab/ref/license.html)
