#include "HelperFunctions.h"

double xor2(double a, double b)
{
    int trueCount =
        (a != 0.0) +
        (b != 0.0);

    return static_cast<double>(trueCount % 2);
}

double xor3(double a, double b, double c)
{
    int trueCount =
        (a != 0.0) +
        (b != 0.0) +
        (c != 0.0);

    return static_cast<double>(trueCount % 2);
}

double xor4(double a, double b, double c, double d)
{
    int trueCount =
        (a != 0.0) +
        (b != 0.0) +
        (c != 0.0) +
        (d != 0.0);

    return static_cast<double>(trueCount % 2);
}