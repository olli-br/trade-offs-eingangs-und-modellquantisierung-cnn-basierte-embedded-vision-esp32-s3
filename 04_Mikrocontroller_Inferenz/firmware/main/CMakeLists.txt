if(DEFINED ENV{DEPLOYMENT_GENERATED_DIR} AND NOT "$ENV{DEPLOYMENT_GENERATED_DIR}" STREQUAL "")
  file(TO_CMAKE_PATH "$ENV{DEPLOYMENT_GENERATED_DIR}" DEPLOYMENT_GENERATED_DIR)
elseif(DEFINED DEPLOYMENT_GENERATED_DIR AND NOT "${DEPLOYMENT_GENERATED_DIR}" STREQUAL "")
  file(TO_CMAKE_PATH "${DEPLOYMENT_GENERATED_DIR}" DEPLOYMENT_GENERATED_DIR)
else()
  message(FATAL_ERROR "DEPLOYMENT_GENERATED_DIR muss auf den extern erzeugten Asset-Ordner zeigen")
endif()

foreach(required_file model_data.cc verification_data.cc model_data.h verification_data.h)
  if(NOT EXISTS "${DEPLOYMENT_GENERATED_DIR}/${required_file}")
    message(FATAL_ERROR "Generiertes Deployment-Asset fehlt: ${DEPLOYMENT_GENERATED_DIR}/${required_file}")
  endif()
endforeach()

idf_component_register(
    SRCS "main.cpp"
    INCLUDE_DIRS "." "${DEPLOYMENT_GENERATED_DIR}"
)

target_sources(${COMPONENT_LIB} PRIVATE
    "${DEPLOYMENT_GENERATED_DIR}/model_data.cc"
    "${DEPLOYMENT_GENERATED_DIR}/verification_data.cc"
)

target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -DESP_NN)