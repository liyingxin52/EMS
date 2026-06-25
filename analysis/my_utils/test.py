# import matplotlib.pyplot as plt
# import numpy as np
# import matplotlib.colors as mcolors
# import matplotlib.patches as mpatches
#
# # 定义矩阵
# matrix = np.array([
#     [1, 1, 2, 1, 1],
#     [1, 1, 2, 1, 1]
# ])
#
# # 为矩阵的每个值定义颜色
# gray = '#DEDEDE'
# yellow = '#FFCA46'
# blue = '#1BA1E2'
# cmap = mcolors.ListedColormap([gray, yellow, blue])
# fig, ax = plt.subplots()
# norm = mcolors.BoundaryNorm(boundaries=[-0.5, 0.5, 1.5, 2.5], ncolors=cmap.N)
# cax = ax.matshow(matrix, cmap=cmap, norm=norm)
# legend_patches = [
#     mpatches.Patch(color=yellow, label='Former-biased'),
#     mpatches.Patch(color=blue, label='Recent-biased'),
#     mpatches.Patch(color=gray, label='Evicted'),
# ]
#
# plt.legend(handles=legend_patches, loc='lower center', bbox_to_anchor=(0.5, -0.5),
#            fancybox=True, shadow=True, ncol=3)
#
# plt.tight_layout()
# plt.show()


import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# 创建自定义颜色映射，从红色到蓝色

# use this!
# cmap = mcolors.LinearSegmentedColormap.from_list("custom_cmap", ["#D25400", "#FFE6CC"])
cmap = mcolors.LinearSegmentedColormap.from_list("custom_cmap", ["#264e8e", "#DCE2F7"]) # dark blue for sparsity
# cmap = mcolors.LinearSegmentedColormap.from_list("custom_cmap", ["#B0291B", "#FAEAEA"]) # red for redundancy

# cmap = mcolors.LinearSegmentedColormap.from_list("custom_cmap", ["#16A086", "#E0F5DF"])


# # use this !
# greens = plt.cm.Greens(np.linspace(0, 1, 10))
# cmap = mcolors.LinearSegmentedColormap.from_list("custom_cmap", [greens[1], greens[7]])


# oranges = plt.cm.Oranges(np.linspace(0, 1, 10))
# cmap = mcolors.LinearSegmentedColormap.from_list("custom_cmap", [oranges[1], oranges[7]])

# cmap = plt.cm.get_cmap('Greens')

# 生成示例数据
data = np.linspace(0, 100, 100).reshape(10, 10)

# 绘制图像，使用自定义的 cmap
plt.imshow(data, cmap=cmap, aspect='auto')

# 添加颜色条
plt.colorbar()

# 显示图像
plt.show()
