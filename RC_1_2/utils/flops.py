from ptflops import get_model_complexity_info

def compute_model_complexity(model, img_size):

    macs, params = get_model_complexity_info(
        model,
        (3, img_size, img_size),
        as_strings=False,
        print_per_layer_stat=False
    )

    macs = int(macs) if macs is not None else 0
    params = int(params) if params is not None else 0

    flops = 2 * macs

    return {
        "params": params,
        "macs": macs,
        "flops": flops
    }