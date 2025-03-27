import pandas as pd

def generate_data(num_points):
    vk = 10
    xk = 0

    data_dict = []
    for _ in range(num_points):
        xk_n = xk + 0.1*vk
        data_dict.append({ 'xk': xk, 'vk': vk, 'xk+1': xk_n, 'vk+1': vk })
        xk = xk_n
    
    df = pd.DataFrame(data_dict)
    return df.dropna()


generate_data(300)