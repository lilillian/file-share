from ais_bench.benchmark.models import VLLMCustomAPIChat

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChat,
        abbr="qwen4_api",
        path='/mnt/share/weight/Qwen4-35B-A3B-W4A8C8-20261214',
        model='Qwen4-35B-A3B-W4A8C8-PLE-MXFP8',
        stream=True,
        request_rate=0.0,
        traffic_cfg=dict(burstiness=0),
        use_timestamp=False,
        retry=2,
        api_key="",
        host_ip='195.121.25.9',
        host_port=8110,
        url="",
        max_out_len=1024,
        batch_size=111,
        trust_remote_code=True,
        generation_kwargs=dict(
            temperature=0,
            ignore_eos=True,
            chat_template_kwargs=dict(enable_thinking=False),
            cache_salt='16k-1k-pure-d',
        ),
    )
]
