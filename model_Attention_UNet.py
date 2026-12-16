from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Conv2DTranspose
from tensorflow.keras.layers import concatenate, Dropout
from tensorflow.keras.layers import Activation, add, multiply

# Attention block
def attention_gate(x, g, inter_channels):
    theta_x = Conv2D(inter_channels, (1, 1), padding='same')(x)
    phi_g   = Conv2D(inter_channels, (1, 1), padding='same')(g)

    add_xg = add([theta_x, phi_g])
    act_xg = Activation('relu')(add_xg)

    psi = Conv2D(1, (1, 1), padding='same')(act_xg)
    psi = Activation('sigmoid')(psi)

    out = multiply([x, psi])
    return out


def model_attention_unet(num_outputs, IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS):

    inputs = Input((IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))

    # Encoder
    c1 = Conv2D(64/2, 3, activation='relu', padding='same', kernel_initializer='he_normal')(inputs)
    c1 = Dropout(0.1)(c1)
    c1 = Conv2D(64/2, 3, activation='relu', padding='same', kernel_initializer='he_normal')(c1)
    p1 = MaxPooling2D()(c1)

    c2 = Conv2D(128/2, 3, activation='relu', padding='same', kernel_initializer='he_normal')(p1)
    c2 = Dropout(0.1)(c2)
    c2 = Conv2D(128/2, 3, activation='relu', padding='same', kernel_initializer='he_normal')(c2)
    p2 = MaxPooling2D()(c2)

    c3 = Conv2D(256/2, 3, activation='relu', padding='same', kernel_initializer='he_normal')(p2)
    c3 = Dropout(0.2)(c3)
    c3 = Conv2D(256/2, 3, activation='relu', padding='same', kernel_initializer='he_normal')(c3)
    p3 = MaxPooling2D()(c3)

    c4 = Conv2D(512/2, 3, activation='relu', padding='same', kernel_initializer='he_normal')(p3)
    c4 = Dropout(0.2)(c4)
    c4 = Conv2D(512/2, 3, activation='relu', padding='same', kernel_initializer='he_normal')(c4)
    p4 = MaxPooling2D()(c4)

    # Bottleneck
    c5 = Conv2D(1024/2, 3, activation='relu', padding='same', kernel_initializer='he_normal')(p4)
    c5 = Dropout(0.3)(c5)
    c5 = Conv2D(1024/2, 3, activation='relu', padding='same', kernel_initializer='he_normal')(c5)

    # Decoder with Attention
    u6 = Conv2DTranspose(512/2, 2, strides=2, padding='same')(c5)
    a4 = attention_gate(c4, u6, 256/2)
    u6 = concatenate([u6, a4])
    c6 = Conv2D(512/2, 3, activation='relu', padding='same')(u6)
    c6 = Dropout(0.2)(c6)
    c6 = Conv2D(512/2, 3, activation='relu', padding='same')(c6)

    u7 = Conv2DTranspose(256/2, 2, strides=2, padding='same')(c6)
    a3 = attention_gate(c3, u7, 128/2)
    u7 = concatenate([u7, a3])
    c7 = Conv2D(256/2, 3, activation='relu', padding='same')(u7)
    c7 = Dropout(0.2)(c7)
    c7 = Conv2D(256/2, 3, activation='relu', padding='same')(c7)

    u8 = Conv2DTranspose(128/2, 2, strides=2, padding='same')(c7)
    a2 = attention_gate(c2, u8, 64/2)
    u8 = concatenate([u8, a2])
    c8 = Conv2D(128/2, 3, activation='relu', padding='same')(u8)
    c8 = Dropout(0.1)(c8)
    c8 = Conv2D(128/2, 3, activation='relu', padding='same')(c8)

    u9 = Conv2DTranspose(64/2, 2, strides=2, padding='same')(c8)
    a1 = attention_gate(c1, u9, 32/2)
    u9 = concatenate([u9, a1])
    c9 = Conv2D(64/2, 3, activation='relu', padding='same')(u9)
    c9 = Dropout(0.1)(c9)
    c9 = Conv2D(64/2, 3, activation='relu', padding='same')(c9)

    outputs = Conv2D(num_outputs, (1, 1), activation='softmax')(c9)

    model = Model(inputs=[inputs], outputs=[outputs])

    return model


'''
how to use:

from model_Attention_UNet import model_attention_unet

model= model_attention_unet(num_outputs, IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)
'''