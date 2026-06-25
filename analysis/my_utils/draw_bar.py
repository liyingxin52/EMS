

def head_percentage(color1, color2, color3, title_desp):
    import matplotlib.pyplot as plt
    import os

    categories = ['{}'.format(i) for i in range(1, len(color1) + 1)]  # 生成32个类别的标签
    # head信息被取均值了

    # 绘制水平条形图
    plt.figure(figsize=(8, 3))  # 可以根据需要调整图形大小

    # 因为我们要展示两色块，所以需要调整位置
    bar_width = 0.7
    index = range(len(categories))

    # ax = plt.gca()
    # ax.spines['top'].set_visible(False)
    # ax.spines['right'].set_visible(False)
    # ax.spines['bottom'].set_visible(False)
    # ax.spines['left'].set_visible(False)

    gray = '#FFFFFF'
    yellow = '#FEAF16'
    blue = '#1BA1E2'
    red = '#EA716C'

    # 绘制第一个色块
    plt.bar(index, color3, bar_width, label='local-only', color=red)
    # 绘制第二个色块，注意位置需要左移
    plt.bar(index, color2, bar_width, bottom=color3, label='local-aware', color=yellow)
    # 绘制第三个色块，注意位置需要左移
    color12 = [x + y for x, y in zip(color3, color2)]
    plt.bar(index, color1, bar_width, bottom=color12, label='global-aware', color=blue)

    plt.xlim(-0.5, len(index) - 0.5)
    plt.ylim(0, color1[0] + color2[0] + color3[0])

    plt.ylabel('Average token number')  # X轴标签
    plt.xlabel('Layer Index')  # Y轴标签
    # plt.title(title_desp)  # 图形标题
    plt.xticks(index, categories)  # 设置Y轴的刻度标签
    plt.legend(loc='upper right')  # 显示图例

    # 显示图形
    plt.tight_layout()  # 自动调整子图参数

    save_path = f'./outputs/new_heavy_selection/bar_fig/'
    os.makedirs(save_path, exist_ok=True)
    plt.savefig(f'{save_path}{title_desp}.png', dpi=800, bbox_inches='tight', pad_inches=0.05)

    # plt.show()


# # 256+256 gov_report sample 6
# data1 = [1946, 1538, 2324, 2051, 2157, 1826, 1855, 1907, 1873, 1870, 1892, 1824, 1864, 1952, 1718, 2009, 1912, 2106, 2105, 1867, 1871, 1677, 1900, 1858, 1746, 1826, 1701, 2076, 2007, 1905, 2079, 1889] # h2o
# data2 = [2150, 2558, 1772, 2045, 1939, 2270, 2241, 2189, 2223, 2226, 2204, 2272, 2232, 2144, 2378, 2087, 2184, 1990, 1991, 2229, 2225, 2419, 2196, 2238, 2350, 2270, 2395, 2020, 2089, 2191, 2017, 2207] # snapkv
# color1 = [x/32 for x in data1] # h2o
# color2 = [x/32-32 for x in data2] # snapkv
# color3 = [32] * 32 # local-only
# head_percentage(color1, color2, color3, 'selected token2')

# # 512+0 gov_report sample 6
# data1 = [1933, 1527, 2315, 2126, 2190, 1998, 1950, 1791, 1846, 1920, 1799, 1682, 1737, 1824, 1799, 1958, 1983, 1845, 2054, 1774, 1734, 1801, 2037, 1971, 1897, 1993, 1965, 2151, 2011, 1861, 2085, 1850] # h2o
# data2 = [2163, 2569, 1781, 1970, 1906, 2098, 2146, 2305, 2250, 2176, 2297, 2414, 2359, 2272, 2297, 2138, 2113, 2251, 2042, 2322, 2362, 2295, 2059, 2125, 2199, 2103, 2131, 1945, 2085, 2235, 2011, 2246] # snapkv
# color1 = [x/32 for x in data1] # h2o
# color2 = [x/32-32 for x in data2] # snapkv
# color3 = [32] * 32 # local-only
# head_percentage(color1, color2, color3, 'selected token2')

# # all sel 128 gov_report sample 6
# data1 = [1712, 1188, 748, 308, 1121, 883, 895, 1196, 782, 950, 1033, 864, 802, 1127, 974, 1146, 1286, 1483, 1600, 1431, 1730, 1626, 1486, 1353, 1581, 1415, 1185, 1075, 1273, 1272, 1143, 699] # h2o
# data2 = [2384, 2908, 3348, 3788, 2975, 3213, 3201, 2900, 3314, 3146, 3063, 3232, 3294, 2969, 3122, 2950, 2810, 2613, 2496, 2665, 2366, 2470, 2610, 2743, 2515, 2681, 2911, 3021, 2823, 2824, 2953, 3397] # snapkv
# color1 = [x/32 for x in data1] # h2o
# color2 = [x/32-32 for x in data2] # snapkv
# color3 = [32] * 32 # local-only
# head_percentage(color1, color2, color3, 'selected token2')

# # all sel 256 gov_report sample 6
# data1 = [4285, 3120, 2865, 1753, 3603, 2964, 3043, 3887, 2908, 3295, 3552, 3162, 3085, 3724, 3333, 3666, 4082, 4134, 4485, 4150, 4566, 4147, 4040, 3651, 4168, 3717, 3380, 3311, 3659, 3783, 3381, 2383] # h2o
# data2 = [3907, 5072, 5327, 6439, 4589, 5228, 5149, 4305, 5284, 4897, 4640, 5030, 5107, 4468, 4859, 4526, 4110, 4058, 3707, 4042, 3626, 4045, 4152, 4541, 4024, 4475, 4812, 4881, 4533, 4409, 4811, 5809] # snapkv
# color1 = [x/32 for x in data1] # h2o
# color2 = [x/32-32 for x in data2] # snapkv
# color3 = [32] * 32 # local-only
# head_percentage(color1, color2, color3, 'sel_256')

# # all sel 256 (ratio 0.2) gov_report sample 6
# data1 = [20, 112, 37, 5, 302, 243, 154, 378, 168, 217, 375, 291, 214, 308, 366, 276, 562, 633, 726, 588, 957, 776, 703, 640, 859, 717, 557, 392, 589, 595, 616, 136] # h2o
# data2 = [8172, 8080, 8155, 8187, 7890, 7949, 8038, 7814, 8024, 7975, 7817, 7901, 7978, 7884, 7826, 7916, 7630, 7559, 7466, 7604, 7235, 7416, 7489, 7552, 7333, 7475, 7635, 7800, 7603, 7597, 7576, 8056] # snapkv
# color1 = [x/32 for x in data1] # h2o
# color2 = [x/32-32 for x in data2] # snapkv
# color3 = [32] * 32 # local-only
# head_percentage(color1, color2, color3, 'selected token2')

# # all sel 256 (ratio 0.5) gov_report sample 6
# data1 = [1470, 1103, 765, 361, 1772, 1396, 1248, 1862, 1160, 1507, 1737, 1482, 1351, 1869, 1746, 1658, 2320, 2413, 2697, 2299, 2855, 2472, 2344, 2032, 2536, 2218, 1848, 1681, 2071, 2148, 2041, 918] # h2o
# data2 = [6722, 7089, 7427, 7831, 6420, 6796, 6944, 6330, 7032, 6685, 6455, 6710, 6841, 6323, 6446, 6534, 5872, 5779, 5495, 5893, 5337, 5720, 5848, 6160, 5656, 5974, 6344, 6511, 6121, 6044, 6151, 7274] # snapkv
# color1 = [x/32 for x in data1] # h2o
# color2 = [x/32-32 for x in data2] # snapkv
# color3 = [32] * 32 # local-only
# head_percentage(color1, color2, color3, 'selected token2')

# all sel 1024 gov_report sample 6
data1 = [20993, 17027, 21182, 18962, 23080, 20701, 21284, 23782, 21785, 22572, 23769, 23130, 22666, 23388, 23288, 23257, 24746, 23766, 24595, 23748, 24366, 22625, 23379, 21541, 23190, 22661, 21670, 21796, 22441, 23502, 21568, 20661] # h2o
data2 = [11775, 15741, 11586, 13806, 9688, 12067, 11484, 8986, 10983, 10196, 8999, 9638, 10102, 9380, 9480, 9511, 8022, 9002, 8173, 9020, 8402, 10143, 9389, 11227, 9578, 10107, 11098, 10972, 10327, 9266, 11200, 12107] # snapkv
color1 = [x/32 for x in data1] # h2o
color2 = [x/32-32 for x in data2] # snapkv
color3 = [32] * 32 # local-only
head_percentage(color1, color2, color3, 'sel_1024')

# # all sel 1024 (ratio 0.2) gov_report sample 6
# data1 = [592, 1530, 6311, 4633, 10220, 7694, 6103, 9044, 7277, 9208, 11260, 10165, 9483, 8995, 11143, 8446, 12241, 10885, 12082, 10279, 11494, 9369, 10096, 8688, 11189, 10020, 9275, 9779, 11222, 11145, 10254, 6078] # h2o
# data2 = [32176, 31238, 26457, 28135, 22548, 25074, 26665, 23724, 25491, 23560, 21508, 22603, 23285, 23773, 21625, 24322, 20527, 21883, 20686, 22489, 21274, 23399, 22672, 24080, 21579, 22748, 23493, 22989, 21546, 21623, 22514, 26690] # snapkv
# color1 = [x/32 for x in data1] # h2o
# color2 = [x/32-32 for x in data2] # snapkv
# color3 = [32] * 32 # local-only
# head_percentage(color1, color2, color3, 'selected token2')

# # all sel 1024 (ratio 0.5) gov_report sample 6
# data1 = [8263, 6724, 14451, 12146, 17996, 14792, 14564, 17828, 15375, 16999, 18926, 18450, 17350, 17678, 18725, 17304, 20087, 18552, 19854, 18424, 19281, 17169, 18023, 16160, 18666, 17880, 16640, 16816, 17877, 18989, 16975, 14647] # h2o
# data2 = [24505, 26044, 18317, 20622, 14772, 17976, 18204, 14940, 17393, 15769, 13842, 14318, 15418, 15090, 14043, 15464, 12681, 14216, 12914, 14344, 13487, 15599, 14745, 16608, 14102, 14888, 16128, 15952, 14891, 13779, 15793, 18121] # snapkv
# color1 = [x/32 for x in data1] # h2o
# color2 = [x/32-32 for x in data2] # snapkv
# color3 = [32] * 32 # local-only
# head_percentage(color1, color2, color3, 'selected token2')

