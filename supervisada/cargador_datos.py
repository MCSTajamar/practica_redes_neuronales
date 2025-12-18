"""
Cargador de Datos - Weather (MNIST y Weather)
"""

import numpy as np
import pandas as pd
import os
from pathlib import Path
from typing import Tuple
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split


class CargadorDatos:
    """Clase para cargar y preprocesar datos"""
    
    def __init__(self, ruta_proyecto: str = None):
        """
        Inicializar cargador de datos
        
        Args:
            ruta_proyecto: Ruta al proyecto
        """
        if ruta_proyecto is None:
            self.ruta_proyecto = Path(__file__).parent.parent
        else:
            self.ruta_proyecto = Path(ruta_proyecto)
        
        self.ruta_datos = self.ruta_proyecto / "data"
        self.ruta_datos.mkdir(exist_ok=True)
    
    def cargar_weather(self, normalizacion: str = 'minmax') -> Tuple[np.ndarray, np.ndarray]:
        """
        Cargar datos meteorológicos de Sudamérica
        
        Args:
            normalizacion: 'minmax' o 'standar'
        
        Returns:
            (X_train, X_test) - Datos de entrenamiento y prueba
        """
        ruta_csv = self.ruta_proyecto / "southamerica_0_regional_monthly.csv"
        
        if not ruta_csv.exists():
            raise FileNotFoundError(f"Archivo no encontrado: {ruta_csv}")
        
        print(f"📁 Cargando Weather desde: {ruta_csv}")
        
        # Cargar datos
        df = pd.read_csv(ruta_csv)
        
        # Mostrar información
        print(f"   Forma original: {df.shape}")
        print(f"   Columnas: {df.columns.tolist()}")
        
        # Seleccionar columnas numéricas
        columnas_numericas = df.select_dtypes(include=[np.number]).columns
        X = df[columnas_numericas].values
        
        # Eliminar filas con NaN
        mask = ~np.isnan(X).any(axis=1)
        X = X[mask]
        
        print(f"   Después de limpiar: {X.shape}")
        
        # Normalizar
        if normalizacion == 'minmax':
            scaler = MinMaxScaler()
        else:
            scaler = StandardScaler()
        
        X = scaler.fit_transform(X)
        
        # Dividir en train/test
        X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)
        
        print(f"✅ Weather cargado: Train {X_train.shape}, Test {X_test.shape}\n")
        
        return X_train, X_test
    
    def cargar_mnist(self, tipo: str = 'digits') -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Cargar datos MNIST
        
        Args:
            tipo: 'digits' (sklearn) o 'mnist' (descargado)
        
        Returns:
            (X_train, y_train, X_test, y_test)
        """
        try:
            from sklearn.datasets import load_digits
            
            print("📁 Cargando MNIST desde Scikit-learn...")
            
            digits = load_digits()
            X = digits.data / 16.0  # Normalizar a [0, 1]
            y = digits.target
            
            print(f"   Forma de datos: {X.shape}")
            print(f"   Número de clases: {len(np.unique(y))}")
            
            # Dividir en train/test
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # One-hot encoding
            y_train_onehot = np.eye(10)[y_train]
            y_test_onehot = np.eye(10)[y_test]
            
            print(f"✅ MNIST cargado: Train {X_train.shape}, Test {X_test.shape}\n")
            
            return X_train, y_train_onehot, X_test, y_test_onehot
        
        except Exception as e:
            print(f"❌ Error al cargar MNIST: {e}")
            return None, None, None, None
    
    def cargar_mnist_hvn(self, modo: str = 'train') -> Tuple[np.ndarray, np.ndarray]:
        """
        Cargar MNIST desde archivo si está disponible
        
        Args:
            modo: 'train' o 'test'
        
        Returns:
            (X, y)
        """
        ruta_mnist = self.ruta_datos / "mnist"
        
        try:
            if modo == 'train':
                X = np.load(ruta_mnist / "train_images.npy")
                y = np.load(ruta_mnist / "train_labels.npy")
            else:
                X = np.load(ruta_mnist / "test_images.npy")
                y = np.load(ruta_mnist / "test_labels.npy")
            
            # Normalizar
            X = X / 255.0
            X = X.reshape(X.shape[0], -1)  # Flatten
            
            print(f"✅ MNIST {modo} cargado: {X.shape}")
            
            return X, y
        
        except FileNotFoundError:
            print(f"⚠️  MNIST no encontrado en {ruta_mnist}")
            return None, None
    
    def crear_dataset_sintético(self, n_muestras: int = 1000, 
                                n_features: int = 10, n_clases: int = 2) -> Tuple[np.ndarray, np.ndarray]:
        """
        Crear dataset sintético para pruebas
        
        Args:
            n_muestras: Número de muestras
            n_features: Número de características
            n_clases: Número de clases
        
        Returns:
            (X, y_onehot)
        """
        print(f"📁 Generando dataset sintético: {n_muestras} muestras, {n_features} features, {n_clases} clases")
        
        np.random.seed(42)
        X = np.random.randn(n_muestras, n_features)
        
        # Crear etiquetas
        y = np.random.randint(0, n_clases, n_muestras)
        y_onehot = np.eye(n_clases)[y]
        
        print(f"✅ Dataset sintético creado: {X.shape}\n")
        
        return X, y_onehot
    
    def normalizar_datos(self, X_train: np.ndarray, X_test: np.ndarray, 
                        metodo: str = 'minmax') -> Tuple[np.ndarray, np.ndarray]:
        """
        Normalizar datos
        
        Args:
            X_train: Datos de entrenamiento
            X_test: Datos de prueba
            metodo: 'minmax' o 'standar'
        
        Returns:
            (X_train_norm, X_test_norm)
        """
        if metodo == 'minmax':
            scaler = MinMaxScaler()
        else:
            scaler = StandardScaler()
        
        X_train_norm = scaler.fit_transform(X_train)
        X_test_norm = scaler.transform(X_test)
        
        return X_train_norm, X_test_norm
    
    def describir_datos(self, X: np.ndarray, nombre: str = "Datos"):
        """Mostrar información de los datos"""
        print(f"\n📊 Información de {nombre}:")
        print(f"   Forma: {X.shape}")
        print(f"   Tipo: {X.dtype}")
        print(f"   Min: {X.min():.4f}")
        print(f"   Max: {X.max():.4f}")
        print(f"   Media: {X.mean():.4f}")
        print(f"   Std: {X.std():.4f}")


# Funciones auxiliares
def obtener_datos_weather():
    """Obtener datos meteorológicos"""
    cargador = CargadorDatos()
    X_train, X_test = cargador.cargar_weather()
    return X_train, X_test


def obtener_datos_mnist():
    """Obtener datos MNIST"""
    cargador = CargadorDatos()
    X_train, y_train, X_test, y_test = cargador.cargar_mnist()
    return X_train, y_train, X_test, y_test


if __name__ == "__main__":
    # Prueba de carga
    cargador = CargadorDatos()
    
    print("=" * 60)
    print("PRUEBA DE CARGADOR DE DATOS")
    print("=" * 60 + "\n")
    
    # Intentar cargar weather
    try:
        X_train_w, X_test_w = cargador.cargar_weather()
        cargador.describir_datos(X_train_w, "Weather - Train")
        cargador.describir_datos(X_test_w, "Weather - Test")
    except Exception as e:
        print(f"❌ Error cargando weather: {e}\n")
    
    # Cargar MNIST
    X_train_m, y_train_m, X_test_m, y_test_m = cargador.cargar_mnist()
    if X_train_m is not None:
        cargador.describir_datos(X_train_m, "MNIST - Train")
        cargador.describir_datos(X_test_m, "MNIST - Test")
    
    # Crear dataset sintético
    X_syn, y_syn = cargador.crear_dataset_sintético(1000, 10, 2)
