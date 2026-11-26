import tensorflow as tf
for g in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(g, True)   # no reserva los 12 GB de golpe

with tf.device('/GPU:0'):
    a = tf.random.normal([8000, 8000])
    print(tf.matmul(a, a).device)     # debe decir GPU:0