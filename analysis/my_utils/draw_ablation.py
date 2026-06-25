import numpy as np
import matplotlib.pyplot as plt


size=(6,4)

def draw_thrd():
    fig, ax = plt.subplots(figsize=size)
    thrd = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 1]
    scores = [29.68, 29.59, 29.84, 30.25, 30.69, 30.93, 30.88, 31.34, 31.28, 31.25,31.27, 31.13, 30.49, 30.82]
    plt.plot(thrd, scores, marker='o', color='dodgerblue')
    plt.plot([0.6], [31.34], marker='*', markersize=15, color='darkorange')
    plt.xlabel('Merge threshold', fontsize=12)
    plt.ylabel('Average score', fontsize=12)
    plt.grid(True, linestyle='-', which='both', color='gray', alpha=0.3)
    plt.show()
    pass


def draw_expand_size():
    fig, ax = plt.subplots(figsize=size)
    thrd = [1, 2, 3, 4, 5, 6, 7, 8]
    scores = [30.05, 30.88, 31.00, 31.34, 31.34, 31.25, 31.04, 30.92]
    plt.plot(thrd, scores, marker='o', color='g')
    plt.plot([4], [31.34], marker='*', markersize=15, color='darkorange')
    plt.xlabel('$\gamma$', fontsize=12)
    plt.ylabel('Average score', fontsize=12)
    plt.grid(True, linestyle='-', which='both', color='gray', alpha=0.3)
    plt.show()
    # 加段隔
    pass


def draw_cache_size():
    fig, ax = plt.subplots(figsize=size)
    thrd = [128, 256, 512, 768, 1024]
    scores = [28.88, 31.34, 31.89, 32.51, 32.47]
    plt.plot(thrd, scores, marker='o', color='brown')
    plt.xlabel('$\gamma$', fontsize=12)
    plt.ylabel('Average score', fontsize=12)
    plt.grid(True, linestyle='-', which='both', color='gray', alpha=0.3)
    plt.show()
    pass



draw_thrd()
# draw_expand_size()
# draw_cache_size()