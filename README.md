# Ridge Regression for Face Recognition

Implementation of Ridge Regression (L2 regularization) for synthetic face recognition, inspired by An, Liu & Venkatesh (2007) - Face Recognition Using Kernel Ridge Regression.

## Overview

This project implements a complete Ridge Regression pipeline for facial recognition using synthetic parametric faces. The implementation includes:

- Manual Ridge Regression using `np.linalg.solve` (no sklearn.Ridge)
- Regular simplex target encoding in R^9 for 10 identities
- Hyperparameter optimization via alpha sweep
- Comprehensive visualizations and sensitivity analysis

## Features

- **Synthetic Face Generation**: 10 parametric face prototypes with Gaussian noise
- **Manual Ridge Implementation**: B = (X^T X + α*I)^(-1) X^T Y
- **Regular Simplex Encoding**: Equidistant vertices for symmetric class representation
- **Alpha Optimization**: Sweep of 50 values in logarithmic scale
- **Visualizations**:
  - Face prototypes and variants
  - Ridge path (coefficient evolution)
  - MSE vs alpha curve
  - Confusion matrix with recall
  - Prediction examples
  - Noise sensitivity analysis

## Results

- **Training Accuracy**: 99.75%
- **Test Accuracy**: 99.50%
- **Optimal Alpha**: ~160
- **Dataset**: 1000 images (10 identities × 100 variants)

## Requirements

```
numpy>=1.21.0
matplotlib>=3.5.0
scikit-learn>=1.0.0  # Only for train_test_split and metrics
```

## Usage

```bash
python ridge_reto_completo.py
```

This will:
1. Generate the synthetic dataset
2. Train Ridge models with different alphas
3. Select optimal alpha based on MSE
4. Generate 7 visualization figures
5. Run noise sensitivity experiment

## Project Structure

- `ridge_reto_completo.py` - Complete implementation covering rubric requirements
- `ml_ridge_faces.py` - Original reference code (uses sklearn.Ridge)
- `fig*.png` - Generated visualizations (7 figures)

## Implementation Details

### Face Parametrization

Each face is defined by 12 geometric parameters:
- Eyes: center positions (x, y) and radius
- Nose: center position, length
- Mouth: center position, width, curvature

### Ridge Regression

Manual implementation using normal equations:
```python
A = X^T @ X + alpha * I
b = X^T @ Y
B = solve(A, b)
```

### Classification

Prediction via minimum distance to simplex vertices:
```python
Y_hat = X @ B
class = argmin(||Y_hat - T_vertices||)
```

## Course Information

**Course**: TE3002B - Implementation of Intelligent Robotics  
**Module**: Deep Learning Week 3  
**Topic**: Ridge Regression (L2 Regularization)

## License

Academic project for educational purposes.
