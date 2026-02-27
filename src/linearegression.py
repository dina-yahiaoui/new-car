import numpy as np

class LinearRegressionCustom:
    """
    Implémentation simple de la régression linéaire multiple
    en utilisant la formule analytique (méthode des moindres carrés).

    Cette classe n'utilise pas scikit-learn, uniquement NumPy.
    """

    def __init__(self):
        self.theta = None  # paramètres du modèle (coefficients + intercept)

    def fit(self, X, y):
        """
        Entraîne le modèle sur les données X et y.

        X : array-like de forme (n_samples, n_features)
        y : array-like de forme (n_samples,)
        """
        # Convertir en numpy array
        X = np.array(X)
        y = np.array(y)

        # Vérifier les dimensions
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        # Ajouter une colonne de 1 pour l'intercept
        ones = np.ones((X.shape[0], 1))
        X_b = np.hstack([ones, X])  # X_b = [1, x1, x2, ...]

        # Calcul de theta = (X^T X)^(-1) X^T y
        # On utilise np.linalg.pinv (pseudo-inverse) pour être plus robuste
        X_transpose = X_b.T
        self.theta = np.linalg.pinv(X_transpose.dot(X_b)).dot(X_transpose).dot(y)

    def predict(self, X):
        """
        Prédit les valeurs de y à partir de nouvelles données X.

        X : array-like de forme (n_samples, n_features)
        retourne : array de prédictions (n_samples,)
        """
        if self.theta is None:
            raise ValueError("Le modèle n'a pas encore été entraîné. Utilisez fit() d'abord.")

        X = np.array(X)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        # Ajouter la colonne de 1 pour l'intercept
        ones = np.ones((X.shape[0], 1))
        X_b = np.hstack([ones, X])

        # y_pred = X_b * theta
        y_pred = X_b.dot(self.theta)
        return y_pred

    def get_params(self):
        """
        Retourne l'intercept et les coefficients séparément.
        """
        if self.theta is None:
            raise ValueError("Le modèle n'a pas encore été entraîné.")
        intercept = self.theta[0]
        coef = self.theta[1:]
        return intercept, coef