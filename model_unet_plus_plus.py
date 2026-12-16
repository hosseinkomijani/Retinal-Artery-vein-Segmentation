from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Conv2DTranspose
from tensorflow.keras.layers import concatenate, Dropout

def conv_block(x, filters, dropout):
    x = Conv2D(filters, 3, activation='relu', padding='same', kernel_initializer='he_normal')(x)
    x = Dropout(dropout)(x)
    x = Conv2D(filters, 3, activation='relu', padding='same', kernel_initializer='he_normal')(x)
    return x


def unet_plus_plus(num_outputs, IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS):

    inputs = Input((IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))

    #  number of filters (important for memory)
    
    #f= [64, 128, 256, 512, 1024]
    #f = [32, 64, 128, 256, 512] # half size because of OOM problem
    f= [16, 32, 64, 128, 256]


    # Encoder
    X0_0 = conv_block(inputs, f[0], 0.1)
    X1_0 = conv_block(MaxPooling2D()(X0_0), f[1], 0.1)
    X2_0 = conv_block(MaxPooling2D()(X1_0), f[2], 0.2)
    X3_0 = conv_block(MaxPooling2D()(X2_0), f[3], 0.2)
    X4_0 = conv_block(MaxPooling2D()(X3_0), f[4], 0.3)

    # Decoder (nested dense skip paths)

    X0_1 = conv_block(concatenate([X0_0, Conv2DTranspose(f[0], 2, strides=2, padding='same')(X1_0)]), f[0], 0.1)

    X1_1 = conv_block(concatenate([X1_0, Conv2DTranspose(f[1], 2, strides=2, padding='same')(X2_0)]), f[1], 0.1)

    X2_1 = conv_block(concatenate([X2_0, Conv2DTranspose(f[2], 2, strides=2, padding='same')(X3_0)]), f[2], 0.2)

    X3_1 = conv_block(concatenate([X3_0, Conv2DTranspose(f[3], 2, strides=2, padding='same')(X4_0)]), f[3], 0.2)

    # Level 2
    X0_2 = conv_block(concatenate([X0_0, X0_1, Conv2DTranspose(f[0], 2, strides=2, padding='same')(X1_1)]), f[0], 0.1)

    X1_2 = conv_block(concatenate([X1_0, X1_1, Conv2DTranspose(f[1], 2, strides=2, padding='same')(X2_1)]), f[1], 0.1)

    X2_2 = conv_block(concatenate([X2_0, X2_1, Conv2DTranspose(f[2], 2, strides=2, padding='same')(X3_1)]), f[2], 0.2)

    # Level 3
    X0_3 = conv_block(concatenate([X0_0, X0_1, X0_2, Conv2DTranspose(f[0], 2, strides=2, padding='same')(X1_2)]), f[0], 0.1)

    X1_3 = conv_block(concatenate([X1_0, X1_1, X1_2, Conv2DTranspose(f[1], 2, strides=2, padding='same')(X2_2)]), f[1], 0.1)

    # Level 4 (final)
    X0_4 = conv_block(concatenate([X0_0, X0_1, X0_2, X0_3, Conv2DTranspose(f[0], 2, strides=2, padding='same')(X1_3)]), f[0], 0.1)

    outputs = Conv2D(num_outputs, (1, 1), activation='softmax')(X0_4)

    model = Model(inputs=[inputs], outputs=[outputs])

    return model


'''
from model_unet_plus_plus import unet_plus_plus

model = unet_plus_plus(num_outputs, IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)
'''
