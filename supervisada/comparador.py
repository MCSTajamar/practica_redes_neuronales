"""
Sistema de Comparación entre Modelos
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List
import time
from pathlib import Path
import json


class ComparadorModelos:
    """Comparar rendimiento de diferentes modelos"""
    
    def __init__(self, ruta_resultados: str = None):
        """
        Inicializar comparador
        
        Args:
            ruta_resultados: Directorio para guardar resultados
        """
        if ruta_resultados is None:
            self.ruta_resultados = Path(__file__).parent.parent / "resultados"
        else:
            self.ruta_resultados = Path(ruta_resultados)
        
        self.ruta_resultados.mkdir(exist_ok=True)
        
        self.resultados = {}
    
    def entrenar_y_comparar(self, modelos: Dict, X_train: np.ndarray, y_train: np.ndarray,
                           X_test: np.ndarray, y_test: np.ndarray,
                           X_val: np.ndarray = None, y_val: np.ndarray = None,
                           epocas: int = 100, batch_size: int = 32) -> Dict:
        """
        Entrenar múltiples modelos y compararlos
        
        Args:
            modelos: Dict con {nombre_modelo: instancia_modelo}
            X_train: Datos de entrenamiento
            y_train: Etiquetas de entrenamiento
            X_test: Datos de prueba
            y_test: Etiquetas de prueba
            X_val: Datos de validación
            y_val: Etiquetas de validación
            epocas: Número de épocas
            batch_size: Tamaño del batch
        
        Returns:
            Diccionario con resultados comparativos
        """
        print("\n" + "="*70)
        print("COMPARACIÓN DE MODELOS")
        print("="*70 + "\n")
        
        self.resultados = {}
        
        for nombre, modelo in modelos.items():
            print(f"\n{'='*70}")
            print(f"Entrenando: {nombre}")
            print(f"{'='*70}")
            
            try:
                # Compilar si es necesario
                if hasattr(modelo, 'compilar'):
                    modelo.compilar()
                
                # Entrenar
                print(f"⏳ Entrenando durante {epocas} épocas...")
                
                if X_val is not None and y_val is not None:
                    historial = modelo.entrenar(X_train, y_train, X_val, y_val, 
                                               epocas=epocas, batch_size=batch_size, verbose=False)
                else:
                    historial = modelo.entrenar(X_train, y_train, None, None,
                                               epocas=epocas, batch_size=batch_size, verbose=False)
                
                # Evaluar
                print(f"📊 Evaluando modelo...")
                metricas = modelo.evaluar(X_test, y_test)
                
                # Almacenar resultados
                resultado = {
                    'nombre': nombre,
                    'tiempo_entrenamiento': historial['tiempo_entrenamiento'],
                    'metricas': metricas,
                    'historial': historial
                }
                
                self.resultados[nombre] = resultado
                
                # Mostrar resultados
                print(f"\n✅ {nombre}")
                print(f"   ⏱️  Tiempo: {historial['tiempo_entrenamiento']:.2f}s")
                for metrica, valor in metricas.items():
                    print(f"   📈 {metrica}: {valor:.6f}")
                
            except Exception as e:
                print(f"\n❌ Error entrenando {nombre}: {e}")
                self.resultados[nombre] = {'error': str(e)}
        
        return self.resultados
    
    def obtener_tabla_comparativa(self) -> pd.DataFrame:
        """Obtener tabla comparativa de resultados"""
        datos = []
        
        for nombre, resultado in self.resultados.items():
            if 'error' not in resultado:
                fila = {
                    'Modelo': nombre,
                    'Tiempo (s)': round(resultado['tiempo_entrenamiento'], 2),
                }
                
                # Agregar métricas
                for metrica, valor in resultado['metricas'].items():
                    fila[metrica.capitalize()] = round(valor, 4)
                
                datos.append(fila)
        
        df = pd.DataFrame(datos)
        return df
    
    def mostrar_comparativa(self):
        """Mostrar tabla comparativa en consola"""
        df = self.obtener_tabla_comparativa()
        
        print("\n" + "="*70)
        print("TABLA COMPARATIVA")
        print("="*70)
        print(df.to_string(index=False))
        print("="*70 + "\n")
    
    def graficar_perdida(self, titulo: str = "Pérdida de Entrenamiento"):
        """Graficar pérdida de entrenamiento"""
        plt.figure(figsize=(12, 6))
        
        for nombre, resultado in self.resultados.items():
            if 'error' not in resultado and 'historial' in resultado:
                historial = resultado['historial']
                if 'historial_perdida' in historial:
                    plt.plot(historial['historial_perdida'], label=nombre, linewidth=2)
                elif 'historial' in historial and 'loss' in historial['historial']:
                    plt.plot(historial['historial']['loss'], label=nombre, linewidth=2)
        
        plt.xlabel('Época')
        plt.ylabel('Pérdida')
        plt.title(titulo)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Guardar
        ruta_archivo = self.ruta_resultados / f"{titulo.replace(' ', '_')}.png"
        plt.savefig(ruta_archivo, dpi=150, bbox_inches='tight')
        print(f"📊 Gráfico guardado en: {ruta_archivo}")
        
        plt.close()
    
    def graficar_accuracy(self, titulo: str = "Precisión de Validación"):
        """Graficar precisión de validación"""
        plt.figure(figsize=(12, 6))
        
        for nombre, resultado in self.resultados.items():
            if 'error' not in resultado and 'historial' in resultado:
                historial = resultado['historial']
                if 'historial_acc' in historial and historial['historial_acc']:
                    plt.plot(historial['historial_acc'], label=nombre, linewidth=2)
                elif 'historial' in historial and 'val_accuracy' in historial['historial']:
                    plt.plot(historial['historial']['val_accuracy'], label=nombre, linewidth=2)
        
        plt.xlabel('Época')
        plt.ylabel('Accuracy')
        plt.title(titulo)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Guardar
        ruta_archivo = self.ruta_resultados / f"{titulo.replace(' ', '_')}.png"
        plt.savefig(ruta_archivo, dpi=150, bbox_inches='tight')
        print(f"📊 Gráfico guardado en: {ruta_archivo}")
        
        plt.close()
    
    def graficar_tiempo(self, titulo: str = "Tiempo de Entrenamiento"):
        """Graficar tiempo de entrenamiento"""
        nombres = []
        tiempos = []
        
        for nombre, resultado in self.resultados.items():
            if 'error' not in resultado:
                nombres.append(nombre)
                tiempos.append(resultado['tiempo_entrenamiento'])
        
        plt.figure(figsize=(10, 6))
        colores = plt.cm.Set3(np.linspace(0, 1, len(nombres)))
        barras = plt.bar(nombres, tiempos, color=colores, edgecolor='black', linewidth=1.5)
        
        # Agregar valores en las barras
        for barra in barras:
            altura = barra.get_height()
            plt.text(barra.get_x() + barra.get_width()/2., altura,
                    f'{altura:.2f}s',
                    ha='center', va='bottom', fontweight='bold')
        
        plt.ylabel('Tiempo (segundos)')
        plt.title(titulo)
        plt.grid(axis='y', alpha=0.3)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        # Guardar
        ruta_archivo = self.ruta_resultados / f"{titulo.replace(' ', '_')}.png"
        plt.savefig(ruta_archivo, dpi=150, bbox_inches='tight')
        print(f"📊 Gráfico guardado en: {ruta_archivo}")
        
        plt.close()
    
    def graficar_metricas(self, metrica: str = 'accuracy', titulo: str = None):
        """Graficar una métrica específica"""
        if titulo is None:
            titulo = f"Comparación: {metrica}"
        
        nombres = []
        valores = []
        
        for nombre, resultado in self.resultados.items():
            if 'error' not in resultado:
                metricas = resultado['metricas']
                if metrica.lower() in {k.lower() for k in metricas.keys()}:
                    nombres.append(nombre)
                    # Buscar la métrica sin importar mayúsculas
                    for k, v in metricas.items():
                        if k.lower() == metrica.lower():
                            valores.append(v)
                            break
        
        if not nombres:
            print(f"⚠️  No se encontró la métrica: {metrica}")
            return
        
        plt.figure(figsize=(10, 6))
        colores = plt.cm.Set3(np.linspace(0, 1, len(nombres)))
        barras = plt.bar(nombres, valores, color=colores, edgecolor='black', linewidth=1.5)
        
        # Agregar valores en las barras
        for barra in barras:
            altura = barra.get_height()
            plt.text(barra.get_x() + barra.get_width()/2., altura,
                    f'{altura:.4f}',
                    ha='center', va='bottom', fontweight='bold')
        
        plt.ylabel(metrica.capitalize())
        plt.title(titulo)
        plt.grid(axis='y', alpha=0.3)
        plt.xticks(rotation=45, ha='right')
        plt.ylim(0, max(valores) * 1.15)
        plt.tight_layout()
        
        # Guardar
        ruta_archivo = self.ruta_resultados / f"{titulo.replace(' ', '_')}.png"
        plt.savefig(ruta_archivo, dpi=150, bbox_inches='tight')
        print(f"📊 Gráfico guardado en: {ruta_archivo}")
        
        plt.close()
    
    def generar_reporte(self, nombre_archivo: str = "reporte_comparacion.json"):
        """Generar reporte en JSON"""
        reporte = {
            'fecha': pd.Timestamp.now().isoformat(),
            'modelos': {}
        }
        
        for nombre, resultado in self.resultados.items():
            if 'error' not in resultado:
                reporte['modelos'][nombre] = {
                    'tiempo_entrenamiento': float(resultado['tiempo_entrenamiento']),
                    'metricas': {k: float(v) for k, v in resultado['metricas'].items()}
                }
            else:
                reporte['modelos'][nombre] = {'error': resultado['error']}
        
        ruta_archivo = self.ruta_resultados / nombre_archivo
        with open(ruta_archivo, 'w') as f:
            json.dump(reporte, f, indent=4)
        
        print(f"📋 Reporte guardado en: {ruta_archivo}")
    
    def mostrar_resumen(self):
        """Mostrar resumen de la comparación"""
        print("\n" + "="*70)
        print("RESUMEN DE COMPARACIÓN")
        print("="*70 + "\n")
        
        # Tabla comparativa
        self.mostrar_comparativa()
        
        # Encontrar mejor modelo por métrica
        df = self.obtener_tabla_comparativa()
        
        if len(df) > 0:
            print("🏆 MEJORES MODELOS:")
            print(f"   ⏱️  Más rápido: {df.loc[df['Tiempo (s)'].idxmin(), 'Modelo']}")
            
            for col in df.columns:
                if col not in ['Modelo', 'Tiempo (s)']:
                    mejor_idx = df[col].idxmax() if 'accuracy' in col.lower() else df[col].idxmin()
                    print(f"   📈 Mejor {col}: {df.loc[mejor_idx, 'Modelo']}")
