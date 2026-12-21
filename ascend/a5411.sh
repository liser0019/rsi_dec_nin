# Source in the a5411 login shell, from the rsi_dec_nin root.
export PATH=/usr/local/python3.12.16/bin:$PATH
export LD_LIBRARY_PATH="/usr/local/python3.12.16/lib:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:/usr/local/dcmi:${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/cann/set_env.sh || return 1
source ascend/env.sh
export RSI_DENSE_ONLY=1
