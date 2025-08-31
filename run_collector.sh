#!/bin/bash
# ArXiv Collector - Safe Run Script
# Prevents deadlocks by configuring thread limits for all parallel libraries

echo "🚀 Starting ArXiv Collector with thread-safe configuration..."

# Prevent conflicts between OpenMP, Tokenizers, and Python threads
export OMP_NUM_THREADS=1           # OpenMP (PyTorch) - one thread per process
export TOKENIZERS_PARALLELISM=false # Disable Rayon threads in tokenizers
export MKL_NUM_THREADS=1           # Intel MKL threads
export NUMEXPR_NUM_THREADS=1       # NumExpr threads
export OPENBLAS_NUM_THREADS=1      # OpenBLAS threads
export VECLIB_MAXIMUM_THREADS=1    # macOS Accelerate framework
export NUMBA_NUM_THREADS=1         # Numba threads

# Additional PyTorch settings for stability
export PYTORCH_ENABLE_MPS_FALLBACK=1  # Fallback for Metal Performance Shaders
export CUDA_LAUNCH_BLOCKING=1         # Synchronous CUDA operations (if CUDA available)

# Logging
echo "📋 Thread configuration:"
echo "   OMP_NUM_THREADS=$OMP_NUM_THREADS"
echo "   TOKENIZERS_PARALLELISM=$TOKENIZERS_PARALLELISM"
echo "   MKL_NUM_THREADS=$MKL_NUM_THREADS"
echo ""

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    echo "🔧 Activating virtual environment..."
    source venv/bin/activate
fi

# Run the collector with all arguments passed through
echo "▶️  Launching main.py with arguments: $@"
echo "-------------------------------------------"
python main.py "$@"

# Capture exit code
EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo "-------------------------------------------"
    echo "✅ Collection completed successfully!"
else
    echo "-------------------------------------------"
    echo "❌ Collection failed with exit code: $EXIT_CODE"
fi

exit $EXIT_CODE