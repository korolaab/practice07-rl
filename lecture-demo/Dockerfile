# Образ демо лекции 7 = образ практики 7 без torchao.
# torchao 0.18 несовместим с torch 2.8 и ломает импорт transformers (Unsloth обходит это
# своими патчами, а демо работает с чистым transformers).
# Сначала соберите образ практики: docker build -t practice07-rl ../full
FROM practice07-rl
RUN pip uninstall -y torchao
