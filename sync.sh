rsync -avzP \
  --exclude ".git" \
  --exclude "__pycache__" \
  --exclude "*.pyc" \
  --exclude ".venv" \
  ./ e0512809@kahuna01.cbis.nus.edu.sg:'/oceanstor/scratch/wohland/Current Members/shaoren/phd_files/imfcsvit-pytorch'

