"""Pi Plus AMP runner with ONNX export at each checkpoint."""

from mjlab.rl.runner import MjlabOnPolicyRunner


class AMPOnPolicyRunner(MjlabOnPolicyRunner):
  export_onnx_on_save = True
