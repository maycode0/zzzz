import json
'''
测试python自定义类如何序列化到json文件

'''


class User:
    def __init__(self, name, age):
        self.name = name
        self.age = age

user = User('张三', 18)
user_dict = user.__dict__

print(type(user_dict))