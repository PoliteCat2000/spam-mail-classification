import matplotlib.pyplot as plt
from src import config

def create_plt(history, title, legend, x_label, y_label):
    x, y = zip(*history)
    plt.plot(x, y)
    plt.title(title)
    plt.legend(legend)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.savefig(config.FIG_PATH / title)
    plt.show()