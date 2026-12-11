//
// Created by Mingyu YANG on 25-2-24.
//
#include <iostream>
#include <fstream>
#include <cstdio>
#include <getopt.h>
#include "IndexLabelElastic.h"

using namespace std;


int main(int argc, char *argv[]) {
    const struct option longopts[] = {
            // General Parameter
            {"help",    no_argument,       0, 'h'},

            // Indexing Path
            {"dataset", required_argument, 0, 'd'},
            {"source",  required_argument, 0, 's'},
    };

    int ind;
    int iarg = 0;
    float elastic_factor = 0.5;
    opterr = 1; //getopt error message (off: 0)

    char dataset[256] = "";
    char source[256] = "";
    char label[256] = "";
    char data_path[256] = "";
    char index_path[256] = "";
    char label_path[256] = "";
    char logger_path[256] = "";
    char file_type[256]= "fvecs";
    int i8_mode = 0;
    while (iarg != -1) {
        iarg = getopt_long(argc, argv, "d:s:l:e:f:qQ", longopts, &ind);
        switch (iarg) {
            case 'd':
                if (optarg) {
                    strcpy(dataset, optarg);
                }
                break;
            case 's':
                if (optarg) {
                    strcpy(source, optarg);
                }
                break;
            case 'l':
                if (optarg) {
                    strcpy(label, optarg);
                }
                break;
            case 'e':
                if (optarg) elastic_factor = atof(optarg);
                break;
            case 'f':
                if (optarg) {
                    strcpy(file_type, optarg);
                }
                break;
            case 'q':
                i8_mode = 1;
                break;
            case 'Q':
                i8_mode = 2;
                break;
        }
    }
    sprintf(data_path, "%s%s_base.%s", source, dataset, file_type);
#ifndef ID_COMPACT
    sprintf(index_path, "%s%s_elastic_%.2f%s.hnsw", source, dataset, elastic_factor, (i8_mode==1 ? "_sq8" : (i8_mode==2 ? "_sq8p" : "")));
#else
    sprintf(index_path, "%s%s_elastic_%.2f%s_compact.hnsw", source, dataset, elastic_factor, (i8_mode==1 ? "_sq8" : (i8_mode==2 ? "_sq8p" : "")));
#endif
    sprintf(label_path, "%s%s_base_%s.txt", source, dataset, label);
    sprintf(logger_path, "./results/%s-%.2f-%s.log", dataset, elastic_factor,label);
    Matrix<float> X(data_path);
    std::vector<int8_t> X8;
    if (i8_mode == 2) {
        X8.resize((size_t) X.n * (size_t) X.d);
        quantize_sq8_perdim(X.data, X8.data(), (size_t) X.n, (size_t) X.d);
        hnswlib::HierarchicalNSWStatic<float>::static_base_data_ = (char *) X8.data();
        std::cout << "SQ8 per-dim enabled, bytes/vec=" << X.d << std::endl;
    } else if (i8_mode == 1) {
        X8.resize((size_t) X.n * (size_t) X.d);
        float step = quantize_sq8(X.data, X8.data(), (size_t) X.n * (size_t) X.d);
        hnswlib::g_i8_scale2 = step * step;
        hnswlib::HierarchicalNSWStatic<float>::static_base_data_ = (char *) X8.data();
        std::cout << "SQ8 enabled, step=" << step << " bytes/vec=" << X.d << std::endl;
    } else {
        hnswlib::HierarchicalNSWStatic<float>::static_base_data_ = (char *) X.data;
    }
    IndexLabelElastic hnsw_elastic(X.n, X.d, X.data);
    if (i8_mode > 0) { hnsw_elastic.set_sq8(i8_mode); hnsw_elastic.set_base_i8(X8.data(), 1.0f); }
    hnsw_elastic.load_base_label_bitmap(label_path);
    hnsw_elastic.set_elastic_factor(elastic_factor);
    hnsw_elastic.build_elastic_index(X);
    hnsw_elastic.save_elastic_index(index_path);
    hnsw_elastic.save_log(logger_path);
    return 0;
}
