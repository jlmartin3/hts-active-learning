
#!/usr/bin/env bash
#set -e

#echo "Creating HTS Active Learning environment..."

#conda env create -f environment.yml

#echo ""
#echo "Installation complete!"
#echo "Activate with: conda activate hts-active-learning"

cd ~/projects/hts-active-learning/scripts/data_processing

python3 fingerprints.py --dataset rCAG_RNA --representation ECFP 
python3 data_split.py --dataset rCAG_RNA --method scaffold

cd ~/projects/hts-active-learning/scripts/active_learning

python3 AL_with_data_split.py --dataset rCAG_RNA --steps 10 --batch_size 1400 --replicates 10 

