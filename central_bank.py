import numpy as np

class CentralBank:
    def aggregate(self, weights):
        coef_list = [w[0] for w in weights]
        intercept_list = [w[1] for w in weights]

        avg_coef = np.mean(coef_list, axis=0)
        avg_intercept = np.mean(intercept_list, axis=0)

        return avg_coef, avg_intercept