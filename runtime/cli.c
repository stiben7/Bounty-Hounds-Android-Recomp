/* Command-line entry: ./bountyhounds [-v] [-t] [-T secs] [-d disc] [-s save] [-m lbn_map] image.bin */
int bh_main(int argc, char **argv);
int main(int argc, char **argv) { return bh_main(argc, argv); }
