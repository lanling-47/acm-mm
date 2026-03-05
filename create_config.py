# 定义 AIMET 配置文件路径
CONFIG_FILE_PATH = "aimet_config_gru.json"

# 创建适合 GRU 的配置文件
def create_aimet_config():
    config_json = """
{
    "defaults": {
        "ops": {
            "is_output_quantized": "True",
            "is_symmetric": "False"
        },
        "params": {
            "is_symmetric": "True",
            "is_unsigned_symmetric": "True"
        }
    },
    "params": {},
    "op_type": {
        "GRU": {
            "is_input_quantized": "True",
            "is_output_quantized": "True",
            "params": {
                "weight_ih": { "is_symmetric": "True" },
                "weight_hh": { "is_symmetric": "True" },
                "bias_ih": { "is_symmetric": "True" },
                "bias_hh": { "is_symmetric": "True" }
            }
        },
        "Gemm": {
            "is_input_quantized": "True",
            "is_output_quantized": "True",
            "params": {
                "weight": { "is_symmetric": "True" }
            }
        }
    },
    "supergroups": [],
    "model_input": {},
    "model_output": {}
}
"""
    with open(CONFIG_FILE_PATH, "w") as f:
        f.write(config_json)

# 在主程序运行前创建配置
create_aimet_config()