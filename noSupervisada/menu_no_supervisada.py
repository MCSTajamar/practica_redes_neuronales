"""
Menú para Redes Neuronales NO SUPERVISADAS
"""

def menu_no_supervisada():
    """Menú de opciones para redes no supervisadas"""
    while True:
        print("\n" + "="*60)
        print("REDES NEURONALES NO SUPERVISADAS")
        print("="*60)
        print("\n1. Implementación Propia (NumPy)")
        print("2. Usando Scikit-learn / TensorFlow")
        print("3. Usando PyTorch")
        print("4. Entrenar y Comparar")
        print("5. Volver al menú principal")
        print("\n" + "-"*60)
        
        opcion = input("Selecciona una opción (1-5): ").strip()
        
        if opcion == "1":
            entrenar_propia_no_sup()
        elif opcion == "2":
            entrenar_sklearn_tf()
        elif opcion == "3":
            entrenar_pytorch_no_sup()
        elif opcion == "4":
            comparar_no_supervisados()
        elif opcion == "5":
            break
        else:
            print("❌ Opción no válida.")


def entrenar_propia_no_sup():
    """Entrenar con implementación propia no supervisada"""
    print("\n" + "="*60)
    print("RED NO SUPERVISADA - IMPLEMENTACIÓN PROPIA")
    print("="*60)
    print("\nOpciones de algoritmos:")
    print("1. Autoencoder (desde cero)")
    print("2. K-means (desde cero)")
    print("3. SOM (Self-Organizing Map)")
    print("\nFuncionalidad en desarrollo...")
    input("\nPresiona Enter para continuar...")


def entrenar_sklearn_tf():
    """Entrenar con Scikit-learn o TensorFlow"""
    print("\n" + "="*60)
    print("RED NO SUPERVISADA - SCIKIT-LEARN / TENSORFLOW")
    print("="*60)
    print("\nOpciones:")
    print("1. K-means (Scikit-learn)")
    print("2. Autoencoder (TensorFlow)")
    print("3. Clustering (Diversos)")
    print("\nFuncionalidad en desarrollo...")
    input("\nPresiona Enter para continuar...")


def entrenar_pytorch_no_sup():
    """Entrenar con PyTorch no supervisado"""
    print("\n" + "="*60)
    print("RED NO SUPERVISADA - PYTORCH")
    print("="*60)
    print("\nOpciones:")
    print("1. Autoencoder")
    print("2. VAE (Variational Autoencoder)")
    print("\nFuncionalidad en desarrollo...")
    input("\nPresiona Enter para continuar...")


def comparar_no_supervisados():
    """Comparar resultados de modelos no supervisados"""
    print("\n" + "="*60)
    print("COMPARACIÓN NO SUPERVISADOS")
    print("="*60)
    print("\nFuncionalidad en desarrollo...")
    print("Comparativas:")
    print("- Propia vs Librerías")
    print("- Tiempo de entrenamiento")
    print("- Calidad de clustering/reconstrucción")
    print("- Consumo de memoria")
    input("\nPresiona Enter para continuar...")
