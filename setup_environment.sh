
#!/usr/bin/env bash
set -e

echo "Creating HTS Active Learning environment..."

conda env create -f environment.yml
 
echo ""
echo "Installation complete!"
echo "Activate with: conda activate hts-active-learning"

